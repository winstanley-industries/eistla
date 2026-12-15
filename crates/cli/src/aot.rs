//! Cached ahead-of-time (AOT) compilation, `codegen`, and `build` subcommands
//! for the standalone `eistla` CLI.

use std::collections::HashMap;
use std::env;
use std::fmt::Write as _;
use std::fs::{self, OpenOptions};
use std::path::{Path, PathBuf};
use std::process::Command;
use std::sync::Arc;
use std::sync::atomic::{AtomicU64, Ordering};
use std::time::{SystemTime, UNIX_EPOCH};

use eistla_cli::run_with_parsed_with_modules;
use eistla_codegen::{EmitOptions, emit_rust_spec};
use eistla_ir::CompiledSpec;
use eistla_runtime::HirEvaluator;
use eistla_runtime::cli::{parse_cli_args, print_early_error, tlc_flag_extra_args};
use eistla_sema::{compile_module_graph, load_module_asts};

const VERSION: &str = env!("CARGO_PKG_VERSION");
static NEXT_TMP_SEQ: AtomicU64 = AtomicU64::new(0);

/// Parsed wrapper options stripped before forwarding TLC/cluster arguments.
#[derive(Clone, Debug, Default, PartialEq, Eq)]
pub struct WrapperFlags {
    pub aot: bool,
    pub no_cache: bool,
    pub cache_dir: Option<PathBuf>,
    pub eistla_root: Option<PathBuf>,
    pub modules: Vec<PathBuf>,
    pub extern_modules: Vec<String>,
}

/// Top-level CLI dispatch mode.
#[derive(Clone, Debug, PartialEq, Eq)]
pub enum CliMode {
    Help,
    Version,
    Codegen(Vec<String>),
    Build(Vec<String>),
    Check {
        wrapper: WrapperFlags,
        tlc_args: Vec<String>,
    },
}

/// Parses top-level CLI arguments into a [`CliMode`].
///
/// Supports TLC-compatible direct invocation (`eistla [flags] <Module>`) as
/// well as `eistla check ...`, `eistla build ...`, `eistla codegen ...`,
/// `--help`, and `--version`.
///
/// # Errors
///
/// Returns `(exit_code, message)` (exit code `151`) if wrapper flags are malformed.
pub fn parse_cli_mode(raw_args: &[String]) -> Result<CliMode, (i32, String)> {
    match raw_args.first().map(String::as_str) {
        None | Some("-h" | "-help" | "--help" | "help") => return Ok(CliMode::Help),
        Some("-V" | "--version" | "version") => return Ok(CliMode::Version),
        Some("codegen") => return Ok(CliMode::Codegen(raw_args[1..].to_vec())),
        Some("build") => return Ok(CliMode::Build(raw_args[1..].to_vec())),
        Some("check") => {
            let (wrapper, tlc_args) = strip_wrapper_flags(&raw_args[1..])?;
            if tlc_args_has_help(&tlc_args) {
                return Ok(CliMode::Help);
            }
            return Ok(CliMode::Check { wrapper, tlc_args });
        }
        _ => {}
    }

    let (wrapper, tlc_args) = strip_wrapper_flags(raw_args)?;
    if tlc_args_has_help(&tlc_args) {
        return Ok(CliMode::Help);
    }
    Ok(CliMode::Check { wrapper, tlc_args })
}

fn tlc_args_has_help(tlc_args: &[String]) -> bool {
    let mut i = 0usize;
    while i < tlc_args.len() {
        let arg = &tlc_args[i];
        if matches!(arg.as_str(), "-h" | "-help" | "--help") {
            return true;
        }
        let extra = tlc_flag_extra_args(tlc_args, i);
        i += 1 + extra;
    }
    false
}

/// Strips `EisTLA` wrapper flags from `args` while preserving TLC/cluster flags
/// and their values untouched.
///
/// # Errors
///
/// Returns `(151, message)` if a wrapper flag is missing or has an empty argument.
pub fn strip_wrapper_flags(args: &[String]) -> Result<(WrapperFlags, Vec<String>), (i32, String)> {
    let mut wrapper = WrapperFlags::default();
    let mut rest = Vec::with_capacity(args.len());

    let mut i = 0usize;
    while i < args.len() {
        let arg = &args[i];
        match arg.as_str() {
            "--aot" => wrapper.aot = true,
            "--no-cache" => wrapper.no_cache = true,
            "--cache-dir" => {
                let val = next_nonempty_flag_value(args, &mut i, "--cache-dir")?;
                wrapper.cache_dir = Some(PathBuf::from(val));
            }
            "--eistla-root" => {
                let val = next_nonempty_flag_value(args, &mut i, "--eistla-root")?;
                wrapper.eistla_root = Some(PathBuf::from(val));
            }
            "--module" => {
                let val = next_nonempty_flag_value(args, &mut i, "--module")?;
                wrapper.modules.push(PathBuf::from(val));
            }
            "--extern-module" => {
                let val = next_nonempty_flag_value(args, &mut i, "--extern-module")?;
                wrapper.extern_modules.push(val);
            }
            _ if arg.starts_with("--cache-dir=") => {
                let val = non_empty_eq_value(arg, "--cache-dir=")?;
                wrapper.cache_dir = Some(PathBuf::from(val));
            }
            _ if arg.starts_with("--eistla-root=") => {
                let val = non_empty_eq_value(arg, "--eistla-root=")?;
                wrapper.eistla_root = Some(PathBuf::from(val));
            }
            _ if arg.starts_with("--module=") => {
                let val = non_empty_eq_value(arg, "--module=")?;
                wrapper.modules.push(PathBuf::from(val));
            }
            _ if arg.starts_with("--extern-module=") => {
                let val = non_empty_eq_value(arg, "--extern-module=")?;
                wrapper.extern_modules.push(val.to_owned());
            }
            _ => {
                rest.push(arg.clone());
                let extra = tlc_flag_extra_args(args, i);
                for offset in 1..=extra {
                    if let Some(val) = args.get(i + offset) {
                        rest.push(val.clone());
                    }
                }
                i += extra;
            }
        }
        i += 1;
    }

    Ok((wrapper, rest))
}

fn next_flag_value(args: &[String], i: &mut usize, flag: &str) -> Result<String, (i32, String)> {
    *i += 1;
    args.get(*i)
        .cloned()
        .ok_or_else(|| (151, format!("Flag `{flag}` requires a value")))
}

fn next_nonempty_flag_value(
    args: &[String],
    i: &mut usize,
    flag: &str,
) -> Result<String, (i32, String)> {
    let val = next_flag_value(args, i, flag)?;
    if val.is_empty() {
        return Err((151, format!("Flag `{flag}` must not be empty")));
    }
    Ok(val)
}

fn non_empty_eq_value<'a>(arg: &'a str, prefix: &str) -> Result<&'a str, (i32, String)> {
    let val = &arg[prefix.len()..];
    if val.is_empty() {
        let flag = prefix.trim_end_matches('=');
        return Err((151, format!("Flag `{flag}` must not be empty")));
    }
    Ok(val)
}

/// Entrypoint called by `main()`.
#[must_use]
pub fn run_main(raw_args: &[String]) -> i32 {
    let mode = match parse_cli_mode(raw_args) {
        Ok(m) => m,
        Err((code, msg)) => {
            let tool = raw_args.iter().any(|a| a == "-tool");
            return print_early_error(tool, code == 151, &msg);
        }
    };

    match mode {
        CliMode::Help => {
            print_help();
            0
        }
        CliMode::Version => {
            println!("eistla {VERSION}");
            0
        }
        CliMode::Codegen(args) => match run_codegen_subcommand(&args) {
            Ok(true) => {
                print_codegen_help();
                0
            }
            Ok(false) => 0,
            Err(err) => {
                eprintln!("eistla codegen: {err}");
                1
            }
        },
        CliMode::Build(args) => match run_build_subcommand(&args) {
            Ok(true) => {
                print_build_help();
                0
            }
            Ok(false) => 0,
            Err(err) => {
                eprintln!("eistla build: {err}");
                1
            }
        },
        CliMode::Check { wrapper, tlc_args } => run_check_mode(&wrapper, &tlc_args),
    }
}

fn print_help() {
    println!(
        "\
eistla {VERSION} — Native TLA+ compiler, parallel runtime, and distributed BFS model checker

USAGE:
  eistla [TLC_FLAGS] [--aot] [--module <Dep.tla>...] <Module[.tla]>
  eistla check [TLC_FLAGS] [--aot] [--module <Dep.tla>...] <Module[.tla]>
  eistla build --spec <Module.tla> [--out <bin>] [--module <Dep.tla>...] [--extern-module <Name>...]
  eistla codegen --spec <Module.tla> --out <out.rs> [--module <Dep.tla>...] [--extern-module <Name>...]

ENGINE & WRAPPER FLAGS:
  --aot                      Compile the module graph to a cached native Rust checker binary
                             (shared Cargo target cache; binds .cfg at startup)
  --cache-dir <dir>          Override AOT cache directory (default: $EISTLA_CACHE_DIR or OS cache)
  --eistla-root <dir>        Override EisTLA source workspace root for AOT path dependencies
  --module <Dep.tla>         Stage an additional dependency TLA+ module (repeatable)
  --extern-module <name>     Declare a runtime-loaded extern module (repeatable)
  --no-cache                 Force rebuilding the cached AOT binary even if already cached

TLC & CLUSTER FLAGS:
  -config <file.cfg>         TLC configuration file (default: <Module>.cfg)
  -workers <N|auto>          Worker threads (default: 1)
  -deadlock                  Disable deadlock checking
  -modelcheck                Explicit BFS model checking mode (default)
  -dfid <N>                  Depth-first iterative deepening up to depth N
  -simulate [num=N,file=P]   Run random simulation traces
  -depth <N>                 Maximum simulation trace depth (default: 100)
  -seed <N>                  RNG seed (default: 1)
  -aril <N>                  RNG aril offset for simulation (default: 0)
  -fp <N>                    Fingerprint polynomial index (default: 1)
  -fpmem <N>                 Fingerprint memory fraction/MB hint
  -fpbits <N>                Fingerprint MSB bits (0..=30)
  -maxSetSize <N>            Maximum enumerated set cardinality (default: 1000000)
  -lncheck <default|final>   Liveness check schedule
  -continue                  Continue checking after safety violations
  -difftrace                 Omit unchanged variables in intermediate trace states
  -view                      Apply VIEW operator to trace/dump state printing
  -terse                     Do not expand symbolic sets in Print/PrintT/ToString
  -coverage <mins>           Print action coverage statistics
  -dump [dot...] <file>      Dump reachable state graph (.dump or DOT .dot)
  -checkpoint <mins>         Write checkpoint metadata (vars.chkpt)
  -recover <dir>             Recover BFS state space from checkpoint directory
  -metadir <dir>             Override metadata/checkpoint directory
  -cleanup                   Delete metadata directory on clean exit
  -userFile <file>           Redirect Print/PrintT output to file
  -generateSpecTE [nomonolith] Generate SpecTE.tla / SpecTE.cfg on violation
  -noGenerateSpecTE          Disable SpecTE generation
  -waitForCheckpoint         Wait for checkpoint flush before exit
  -tool                      Emit TLC -tool machine-readable markers
  -debug                     Print diagnostic info
  -nowarning                 Suppress warnings
  -gzip                      Accept TLC -gzip flag
  -h | -help | --help        Print help and exit 0
  --cluster-nodes <a1,a2,..> Comma-separated host:port list for distributed Stern-Dill BFS
  --node-id <idx>            Zero-based index of this node in --cluster-nodes
  --cluster-batch-size <N>   State batch size for gRPC streaming (default: 256)"
    );
}

fn print_build_help() {
    println!(
        "\
USAGE:
  eistla build --spec <Module.tla> [--out <bin>] [--module <Dep.tla>...] [--extern-module <Name>...]
               [--cache-dir <dir>] [--eistla-root <dir>] [--no-cache]"
    );
}

fn print_codegen_help() {
    println!(
        "\
USAGE:
  eistla codegen --spec <Module.tla> --out <out.rs> [--module <Dep.tla>...] [--extern-module <Name>...]"
    );
}

fn run_check_mode(wrapper: &WrapperFlags, tlc_args: &[String]) -> i32 {
    let parsed = match parse_cli_args(tlc_args) {
        Ok(p) => p,
        Err((code, msg)) => {
            let tool = tlc_args.iter().any(|a| a == "-tool");
            return print_early_error(tool, code == 151, &msg);
        }
    };
    let early_cfg = parsed.clone().into_run_config();
    if let Err(msg) = eistla_runtime::truncate_user_file(&early_cfg) {
        return print_early_error(parsed.tool_mode, true, &msg);
    }

    let work_dir = parsed
        .module_path
        .parent()
        .filter(|p| !p.as_os_str().is_empty())
        .map_or_else(|| PathBuf::from("."), Path::to_path_buf);

    let extern_refs: Vec<&str> = wrapper.extern_modules.iter().map(String::as_str).collect();

    if wrapper.aot {
        let compiled_bin = if wrapper.modules.is_empty() {
            ensure_aot_binary(
                &work_dir,
                &parsed.module,
                &extern_refs,
                wrapper.cache_dir.as_deref(),
                wrapper.eistla_root.as_deref(),
                wrapper.no_cache,
            )
        } else {
            match stage_spec_and_modules(
                "eistla_check_stage",
                &parsed.module_path,
                &wrapper.modules,
            ) {
                Ok((stage, staged_root)) => ensure_aot_binary(
                    stage.path(),
                    &staged_root,
                    &extern_refs,
                    wrapper.cache_dir.as_deref(),
                    wrapper.eistla_root.as_deref(),
                    wrapper.no_cache,
                ),
                Err(msg) => Err(AotError::Spec(msg)),
            }
        };
        let compiled_bin = match compiled_bin {
            Ok(bin) => bin,
            Err(AotError::Spec(msg)) => {
                return print_early_error(parsed.tool_mode, false, &msg);
            }
            Err(AotError::Build(msg)) => {
                return print_aot_build_error(parsed.tool_mode, &msg);
            }
        };

        let mut cmd = Command::new(&compiled_bin);
        cmd.args(tlc_args);
        if wrapper.modules.is_empty() {
            cmd.env_remove("EISTLA_MODULE_PATHS");
        } else {
            let joined = match env::join_paths(&wrapper.modules) {
                Ok(j) => j,
                Err(err) => {
                    return print_early_error(
                        parsed.tool_mode,
                        false,
                        &format!("invalid --module path list: {err}"),
                    );
                }
            };
            cmd.env("EISTLA_MODULE_PATHS", joined);
        }
        let status = match cmd.status() {
            Ok(st) => st,
            Err(err) => {
                return print_aot_build_error(
                    parsed.tool_mode,
                    &format!("failed to execute {}: {err}", compiled_bin.display()),
                );
            }
        };
        return exit_status_code(status);
    }

    let spec = if wrapper.modules.is_empty() {
        eistla_sema::load_module_graph(&work_dir, &parsed.module, &extern_refs)
            .map_err(|err| err.to_string())
    } else {
        stage_spec_and_modules("eistla_check_stage", &parsed.module_path, &wrapper.modules)
            .and_then(|(stage, staged_root)| {
                eistla_sema::load_module_graph(stage.path(), &staged_root, &extern_refs)
                    .map_err(|err| err.to_string())
            })
    };
    let spec = match spec {
        Ok(s) => Arc::new(s),
        Err(msg) => {
            return print_early_error(parsed.tool_mode, false, &msg);
        }
    };

    let eval = HirEvaluator::new(Arc::clone(&spec));
    run_with_parsed_with_modules(parsed, &spec, &eval, &wrapper.modules)
}

fn print_aot_build_error(tool: bool, msg: &str) -> i32 {
    if tool {
        println!("@!@!@STARTMSG 2101:1 @!@!@\neistla --aot: {msg}\n@!@!@ENDMSG 2101 @!@!@");
    } else {
        eprintln!("eistla --aot: {msg}");
    }
    2
}

fn exit_status_code(status: std::process::ExitStatus) -> i32 {
    if let Some(code) = status.code() {
        return code;
    }
    #[cfg(unix)]
    {
        use std::os::unix::process::ExitStatusExt as _;
        if let Some(sig) = status.signal() {
            return 128 + sig;
        }
    }
    2
}

struct TempDirGuard(PathBuf);

impl TempDirGuard {
    fn create(prefix: &str) -> Result<Self, String> {
        let nanos = SystemTime::now()
            .duration_since(UNIX_EPOCH)
            .map_or(0, |d| d.as_nanos());
        let seq = NEXT_TMP_SEQ.fetch_add(1, Ordering::Relaxed);
        let dir =
            env::temp_dir().join(format!("{prefix}_{}_{}_{}", std::process::id(), nanos, seq));
        let _ = fs::remove_dir_all(&dir);
        fs::create_dir_all(&dir).map_err(|e| format!("failed to create staging dir: {e}"))?;
        Ok(Self(dir))
    }

    fn path(&self) -> &Path {
        &self.0
    }
}

impl Drop for TempDirGuard {
    fn drop(&mut self) {
        let _ = fs::remove_dir_all(&self.0);
    }
}

struct SpecToolArgs {
    help: bool,
    spec: Option<PathBuf>,
    out: Option<PathBuf>,
    modules: Vec<PathBuf>,
    extern_modules: Vec<String>,
    cache_dir: Option<PathBuf>,
    eistla_root: Option<PathBuf>,
    no_cache: bool,
}

fn parse_spec_tool_args(
    args: &[String],
    require_out: bool,
    allow_build_opts: bool,
) -> Result<SpecToolArgs, String> {
    let mut spec: Option<PathBuf> = None;
    let mut out: Option<PathBuf> = None;
    let mut modules = Vec::new();
    let mut extern_modules = Vec::new();
    let mut cache_dir: Option<PathBuf> = None;
    let mut eistla_root: Option<PathBuf> = None;
    let mut no_cache = false;

    let mut i = 0usize;
    while i < args.len() {
        let arg = &args[i];
        match arg.as_str() {
            "-h" | "--help" => {
                return Ok(SpecToolArgs {
                    help: true,
                    spec: None,
                    out: None,
                    modules: Vec::new(),
                    extern_modules: Vec::new(),
                    cache_dir: None,
                    eistla_root: None,
                    no_cache: false,
                });
            }
            "--spec" => {
                let val = next_nonempty_flag_value(args, &mut i, "--spec").map_err(|(_, m)| m)?;
                spec = Some(PathBuf::from(val));
            }
            "--out" | "-o" => {
                let val = next_nonempty_flag_value(args, &mut i, arg).map_err(|(_, m)| m)?;
                out = Some(PathBuf::from(val));
            }
            "--module" => {
                let val = next_nonempty_flag_value(args, &mut i, "--module").map_err(|(_, m)| m)?;
                modules.push(PathBuf::from(val));
            }
            "--extern-module" => {
                let val = next_nonempty_flag_value(args, &mut i, "--extern-module")
                    .map_err(|(_, m)| m)?;
                extern_modules.push(val);
            }
            "--cache-dir" if allow_build_opts => {
                let val =
                    next_nonempty_flag_value(args, &mut i, "--cache-dir").map_err(|(_, m)| m)?;
                cache_dir = Some(PathBuf::from(val));
            }
            "--eistla-root" if allow_build_opts => {
                let val =
                    next_nonempty_flag_value(args, &mut i, "--eistla-root").map_err(|(_, m)| m)?;
                eistla_root = Some(PathBuf::from(val));
            }
            "--no-cache" if allow_build_opts => no_cache = true,
            _ if arg.starts_with("--spec=") => {
                let val = non_empty_eq_value(arg, "--spec=").map_err(|(_, m)| m)?;
                spec = Some(PathBuf::from(val));
            }
            _ if arg.starts_with("--out=") || arg.starts_with("-o=") => {
                let prefix = if arg.starts_with("--out=") {
                    "--out="
                } else {
                    "-o="
                };
                let val = non_empty_eq_value(arg, prefix).map_err(|(_, m)| m)?;
                out = Some(PathBuf::from(val));
            }
            _ if arg.starts_with("--module=") => {
                let val = non_empty_eq_value(arg, "--module=").map_err(|(_, m)| m)?;
                modules.push(PathBuf::from(val));
            }
            _ if arg.starts_with("--extern-module=") => {
                let val = non_empty_eq_value(arg, "--extern-module=").map_err(|(_, m)| m)?;
                extern_modules.push(val.to_owned());
            }
            _ if allow_build_opts && arg.starts_with("--cache-dir=") => {
                let val = non_empty_eq_value(arg, "--cache-dir=").map_err(|(_, m)| m)?;
                cache_dir = Some(PathBuf::from(val));
            }
            _ if allow_build_opts && arg.starts_with("--eistla-root=") => {
                let val = non_empty_eq_value(arg, "--eistla-root=").map_err(|(_, m)| m)?;
                eistla_root = Some(PathBuf::from(val));
            }
            other => return Err(format!("unrecognized argument `{other}`")),
        }
        i += 1;
    }

    if spec.is_none() {
        return Err("missing required `--spec` argument".to_owned());
    }
    if require_out && out.is_none() {
        return Err("missing required `--out` argument".to_owned());
    }
    Ok(SpecToolArgs {
        help: false,
        spec,
        out,
        modules,
        extern_modules,
        cache_dir,
        eistla_root,
        no_cache,
    })
}

fn resolve_tla_source_path(src: &Path) -> PathBuf {
    if src.is_file() || src.extension().is_some() {
        return src.to_path_buf();
    }
    let with_ext = src.with_extension("tla");
    if with_ext.is_file() {
        return with_ext;
    }
    src.to_path_buf()
}

fn stage_file(
    stage_dir: &Path,
    src: &Path,
    staged: &mut HashMap<String, PathBuf>,
) -> Result<String, String> {
    let resolved_src = resolve_tla_source_path(src);
    let raw_name = resolved_src
        .file_name()
        .and_then(|s| s.to_str())
        .ok_or_else(|| format!("invalid file name for {}", resolved_src.display()))?;
    let file_name = if Path::new(raw_name)
        .extension()
        .is_some_and(|ext| ext.eq_ignore_ascii_case("tla"))
    {
        raw_name.to_owned()
    } else {
        format!("{raw_name}.tla")
    };

    if let Some(prev) = staged.get(&file_name) {
        if prev != &resolved_src {
            return Err(format!(
                "duplicate staged module filename `{file_name}`: {} vs {}",
                prev.display(),
                resolved_src.display()
            ));
        }
        return Ok(file_name);
    }

    let dst = stage_dir.join(&file_name);
    fs::copy(&resolved_src, &dst).map_err(|e| {
        format!(
            "failed to copy {} to {}: {e}",
            resolved_src.display(),
            dst.display()
        )
    })?;
    staged.insert(file_name.clone(), resolved_src);
    Ok(file_name)
}

fn stage_spec_siblings(
    stage_dir: &Path,
    spec_dir: &Path,
    staged: &mut HashMap<String, PathBuf>,
) -> Result<(), String> {
    let Ok(entries) = fs::read_dir(spec_dir) else {
        return Ok(());
    };
    for entry in entries.flatten() {
        let path = entry.path();
        if path.is_file()
            && path.extension().and_then(|e| e.to_str()) == Some("tla")
            && let Some(name) = path.file_name().and_then(|s| s.to_str())
            && !staged.contains_key(name)
        {
            let _ = stage_file(stage_dir, &path, staged)?;
        }
    }
    Ok(())
}

fn stage_spec_and_modules(
    prefix: &str,
    spec_path: &Path,
    modules: &[PathBuf],
) -> Result<(TempDirGuard, String), String> {
    let stage = TempDirGuard::create(prefix)?;
    let mut staged = HashMap::new();
    let spec_file = stage_file(stage.path(), spec_path, &mut staged)?;
    let root_module = spec_file
        .strip_suffix(".tla")
        .unwrap_or(&spec_file)
        .to_owned();
    for m in modules {
        let _ = stage_file(stage.path(), m, &mut staged)?;
    }
    let spec_dir = spec_path
        .parent()
        .filter(|p| !p.as_os_str().is_empty())
        .unwrap_or_else(|| Path::new("."));
    stage_spec_siblings(stage.path(), spec_dir, &mut staged)?;
    Ok((stage, root_module))
}

fn run_codegen_subcommand(raw_args: &[String]) -> Result<bool, String> {
    let args = parse_spec_tool_args(raw_args, true, false)?;
    if args.help {
        return Ok(true);
    }
    let spec_path = args.spec.expect("required --spec");
    let out = args.out.expect("required --out");
    let extern_refs: Vec<&str> = args.extern_modules.iter().map(String::as_str).collect();

    let spec = if args.modules.is_empty() {
        let work_dir = spec_path
            .parent()
            .filter(|p| !p.as_os_str().is_empty())
            .map_or_else(|| PathBuf::from("."), Path::to_path_buf);
        let stem = spec_path
            .file_name()
            .and_then(|s| s.to_str())
            .ok_or_else(|| format!("invalid spec path {}", spec_path.display()))?;
        let root_module = stem.strip_suffix(".tla").unwrap_or(stem);
        eistla_sema::load_module_graph(&work_dir, root_module, &extern_refs)
            .map_err(|err| format!("failed to compile {}: {err}", spec_path.display()))?
    } else {
        let (stage, root_module) =
            stage_spec_and_modules("eistla_codegen_stage", &spec_path, &args.modules)?;
        eistla_sema::load_module_graph(stage.path(), &root_module, &extern_refs)
            .map_err(|err| format!("failed to compile {}: {err}", spec_path.display()))?
    };

    let rust_src = emit_rust_spec(&spec, &EmitOptions::default());

    if let Some(parent) = out.parent().filter(|p| !p.as_os_str().is_empty()) {
        fs::create_dir_all(parent)
            .map_err(|e| format!("failed to create output dir {}: {e}", parent.display()))?;
    }
    fs::write(&out, rust_src).map_err(|e| format!("failed to write {}: {e}", out.display()))?;
    Ok(false)
}

fn run_build_subcommand(raw_args: &[String]) -> Result<bool, String> {
    let args = parse_spec_tool_args(raw_args, false, true)?;
    if args.help {
        return Ok(true);
    }
    let spec_path = args.spec.expect("required --spec");
    let extern_refs: Vec<&str> = args.extern_modules.iter().map(String::as_str).collect();

    let bin_path = if args.modules.is_empty() {
        let work_dir = spec_path
            .parent()
            .filter(|p| !p.as_os_str().is_empty())
            .map_or_else(|| PathBuf::from("."), Path::to_path_buf);
        let stem = spec_path
            .file_name()
            .and_then(|s| s.to_str())
            .ok_or_else(|| format!("invalid spec path {}", spec_path.display()))?;
        let root_module = stem.strip_suffix(".tla").unwrap_or(stem);
        ensure_aot_binary(
            &work_dir,
            root_module,
            &extern_refs,
            args.cache_dir.as_deref(),
            args.eistla_root.as_deref(),
            args.no_cache,
        )
        .map_err(AotError::into_message)?
    } else {
        let (stage, root_module) =
            stage_spec_and_modules("eistla_build_stage", &spec_path, &args.modules)?;
        ensure_aot_binary(
            stage.path(),
            &root_module,
            &extern_refs,
            args.cache_dir.as_deref(),
            args.eistla_root.as_deref(),
            args.no_cache,
        )
        .map_err(AotError::into_message)?
    };

    if let Some(out) = args.out {
        install_binary_atomically(&bin_path, &out)?;
        println!("{}", out.display());
    } else {
        println!("{}", bin_path.display());
    }
    Ok(false)
}

enum AotError {
    Spec(String),
    Build(String),
}

impl AotError {
    fn into_message(self) -> String {
        match self {
            Self::Spec(m) | Self::Build(m) => m,
        }
    }
}

fn ensure_aot_binary(
    work_dir: &Path,
    root_module: &str,
    extern_modules: &[&str],
    cache_dir_override: Option<&Path>,
    eistla_root_override: Option<&Path>,
    no_cache: bool,
) -> Result<PathBuf, AotError> {
    let graph = load_module_asts(work_dir, root_module, extern_modules)
        .map_err(|err| AotError::Spec(err.to_string()))?;

    let mut module_sources: Vec<(String, Vec<u8>)> = Vec::with_capacity(graph.sources.len());
    for (mod_name, src) in &graph.sources {
        module_sources.push((mod_name.clone(), src.as_bytes().to_vec()));
    }
    module_sources.sort_by(|a, b| a.0.cmp(&b.0));

    let workspace_root = discover_workspace_root(eistla_root_override).map_err(AotError::Build)?;
    let allow_crates_io = env::var_os("EISTLA_ALLOW_CRATES_IO").is_some();
    if workspace_root.is_none() && !allow_crates_io {
        return Err(AotError::Build(
            "Cannot locate EisTLA workspace crates for AOT compilation; pass `--eistla-root <path>` \
             or set `EISTLA_ROOT`, or omit `--aot` to use the built-in interpreter."
                .to_owned(),
        ));
    }

    let rustc_meta = query_rustc_version().map_err(AotError::Build)?;
    let cargo_build_target = env::var("CARGO_BUILD_TARGET").ok();
    let effective_target = effective_cargo_target(&rustc_meta, cargo_build_target.as_deref());
    let rustflags = env::var("RUSTFLAGS").ok();
    let encoded_rustflags = env::var("CARGO_ENCODED_RUSTFLAGS").ok();
    let toolchain_meta = build_toolchain_meta(
        &rustc_meta,
        effective_target.as_deref(),
        rustflags.as_deref(),
        encoded_rustflags.as_deref(),
    );
    let engine_digest = compute_engine_digest(workspace_root.as_deref());
    let key = compute_cache_key(
        root_module,
        &module_sources,
        extern_modules,
        &toolchain_meta,
        workspace_root.as_deref(),
        &engine_digest,
    );

    let cache_dir = resolve_cache_dir(cache_dir_override);
    let bin_dir = cache_dir.join("bins").join(&key);
    let bin_name = format!("{root_module}{}", env::consts::EXE_SUFFIX);
    let cached_bin = bin_dir.join(&bin_name);

    let locks_dir = cache_dir.join("locks");
    fs::create_dir_all(&locks_dir).map_err(|e| {
        AotError::Build(format!(
            "failed to create AOT lock dir {}: {e}",
            locks_dir.display()
        ))
    })?;
    let lock_path = locks_dir.join(format!("{key}.lock"));
    let lock_file = OpenOptions::new()
        .create(true)
        .read(true)
        .write(true)
        .truncate(false)
        .open(&lock_path)
        .map_err(|e| {
            AotError::Build(format!(
                "failed to open AOT lock {}: {e}",
                lock_path.display()
            ))
        })?;
    lock_file
        .lock()
        .map_err(|e| AotError::Build(format!("failed to acquire AOT lock: {e}")))?;

    if !no_cache && cached_bin.is_file() {
        return Ok(cached_bin);
    }

    let compiled_spec = compile_module_graph(&graph, extern_modules)
        .map_err(|err| AotError::Spec(err.to_string()))?;
    build_cached_spec_binary(
        &compiled_spec,
        &key,
        &cache_dir,
        &bin_dir,
        &cached_bin,
        workspace_root.as_deref(),
        effective_target.as_deref(),
    )
    .map_err(AotError::Build)?;

    drop(lock_file);
    Ok(cached_bin)
}

#[cfg(test)]
fn shared_test_target_dir(workspace_root: Option<&Path>, cache_dir: &Path) -> PathBuf {
    if let Some(dir) = env::var_os("CARGO_TARGET_DIR").filter(|v| !v.is_empty()) {
        return PathBuf::from(dir).join("eistla-aot-test-target");
    }
    if let Some(root) = workspace_root {
        return root.join("target").join("eistla-aot-test-target");
    }
    cache_dir.join("target")
}

#[cfg(test)]
fn cleanup_test_target_spec_artifacts(release_dir: &Path, built_bin: &Path, pkg_name: &str) {
    let _ = fs::remove_file(built_bin);
    let _ = fs::remove_file(release_dir.join(format!("{pkg_name}.d")));
    let _ = fs::remove_dir_all(release_dir.join("build").join(pkg_name));
    if let Ok(entries) = fs::read_dir(release_dir.join("deps")) {
        for entry in entries.flatten() {
            if entry
                .file_name()
                .to_str()
                .is_some_and(|name| name.starts_with(pkg_name))
            {
                let path = entry.path();
                if path.is_dir() {
                    let _ = fs::remove_dir_all(&path);
                } else {
                    let _ = fs::remove_file(&path);
                }
            }
        }
    }
}

#[allow(clippy::too_many_arguments)]
fn build_cached_spec_binary(
    spec: &CompiledSpec,
    key: &str,
    cache_dir: &Path,
    bin_dir: &Path,
    cached_bin: &Path,
    workspace_root: Option<&Path>,
    effective_target: Option<&str>,
) -> Result<(), String> {
    let project_dir = cache_dir.join("projects").join(key);
    let src_dir = project_dir.join("src");
    fs::create_dir_all(&src_dir).map_err(|e| {
        format!(
            "failed to create AOT project dir {}: {e}",
            src_dir.display()
        )
    })?;
    fs::create_dir_all(bin_dir)
        .map_err(|e| format!("failed to create AOT bin dir {}: {e}", bin_dir.display()))?;

    #[cfg(test)]
    let target_dir = shared_test_target_dir(workspace_root, cache_dir);
    #[cfg(not(test))]
    let target_dir = cache_dir.join("target");
    fs::create_dir_all(&target_dir).map_err(|e| {
        format!(
            "failed to create shared target dir {}: {e}",
            target_dir.display()
        )
    })?;

    let pkg_name = format!("eistla_spec_{key}");
    // Use `pkg_name` for `[[bin]]` so TLA+ module names like `build`, `deps`,
    // `examples`, or `incremental` never collide with Cargo reserved target dirs,
    // and concurrent builds of different keys never overwrite each other.
    let cargo_toml = render_generated_cargo_toml(&pkg_name, &pkg_name, workspace_root);
    fs::write(project_dir.join("Cargo.toml"), cargo_toml)
        .map_err(|e| format!("failed to write generated Cargo.toml: {e}"))?;

    if let Some(root) = workspace_root {
        let lock_src = root.join("Cargo.lock");
        let lock_dst = project_dir.join("Cargo.lock");
        if lock_src.is_file() {
            let _ = fs::copy(&lock_src, &lock_dst);
        }
    }

    let rust_src = emit_rust_spec(spec, &EmitOptions::default());
    fs::write(src_dir.join("main.rs"), rust_src)
        .map_err(|e| format!("failed to write generated main.rs: {e}"))?;

    let cargo_bin = env::var_os("CARGO").unwrap_or_else(|| "cargo".into());
    let manifest_path = project_dir.join("Cargo.toml");
    let mut cmd = Command::new(&cargo_bin);
    cmd.arg("build")
        .arg("--release")
        .arg("--manifest-path")
        .arg(&manifest_path)
        .arg("--target-dir")
        .arg(&target_dir);
    #[cfg(test)]
    cmd.arg("--config")
        .arg("profile.release.opt-level=1")
        .arg("--config")
        .arg("profile.release.package.\"*\".opt-level=2");
    if let Some(triple) = effective_target {
        // Explicit `--target` overrides any ancestor `.cargo/config.toml` `build.target`.
        cmd.arg("--target").arg(triple);
    }
    let output = cmd
        .current_dir(&project_dir)
        .env("CARGO_TARGET_DIR", &target_dir)
        .output()
        .map_err(|e| format!("failed to invoke cargo: {e}"))?;

    if !output.status.success() {
        let stderr = String::from_utf8_lossy(&output.stderr);
        let stdout = String::from_utf8_lossy(&output.stdout);
        return Err(format!(
            "cargo build failed with status {}:\n{stdout}\n{stderr}",
            output.status
        ));
    }

    let built_bin_name = format!("{pkg_name}{}", env::consts::EXE_SUFFIX);
    let release_dir = match effective_target {
        Some(triple) => target_dir.join(triple).join("release"),
        None => target_dir.join("release"),
    };
    let built_bin = release_dir.join(&built_bin_name);
    if !built_bin.is_file() {
        return Err(format!(
            "cargo build succeeded but expected binary {} was not produced",
            built_bin.display()
        ));
    }

    install_binary_atomically(&built_bin, cached_bin)?;
    #[cfg(test)]
    cleanup_test_target_spec_artifacts(&release_dir, &built_bin, &pkg_name);
    Ok(())
}

fn install_binary_atomically(src: &Path, dst: &Path) -> Result<(), String> {
    let parent = dst
        .parent()
        .filter(|p| !p.as_os_str().is_empty())
        .unwrap_or_else(|| Path::new("."));
    fs::create_dir_all(parent)
        .map_err(|e| format!("failed to create output dir {}: {e}", parent.display()))?;

    let file_name = dst
        .file_name()
        .and_then(|s| s.to_str())
        .unwrap_or("eistla_bin");
    let seq = NEXT_TMP_SEQ.fetch_add(1, Ordering::Relaxed);
    let tmp = parent.join(format!(".{file_name}.tmp.{}.{seq}", std::process::id()));
    fs::copy(src, &tmp)
        .map_err(|e| format!("failed to stage compiled binary {}: {e}", tmp.display()))?;
    if let Err(err) = fs::rename(&tmp, dst) {
        if dst.exists() {
            let _ = fs::remove_file(dst);
            if fs::rename(&tmp, dst).is_ok() {
                return Ok(());
            }
        }
        let _ = fs::remove_file(&tmp);
        return Err(format!(
            "failed to install compiled binary {}: {err}",
            dst.display()
        ));
    }
    Ok(())
}

/// Renders a standalone `Cargo.toml` for a generated TLA+ spec checker binary.
#[must_use]
pub fn render_generated_cargo_toml(
    pkg_name: &str,
    bin_name: &str,
    workspace_root: Option<&Path>,
) -> String {
    let mut out = String::new();
    let _ = writeln!(
        out,
        "[package]\nname = \"{pkg_name}\"\nversion = \"0.1.0\"\nedition = \"2024\"\npublish = false\n"
    );
    let _ = writeln!(
        out,
        "[[bin]]\nname = \"{bin_name}\"\npath = \"src/main.rs\"\n"
    );
    // Prevent Cargo from absorbing this generated crate into an enclosing workspace.
    out.push_str("[workspace]\n\n[dependencies]\n");
    if let Some(root) = workspace_root {
        let ir = root.join("crates").join("ir");
        let runtime = root.join("crates").join("runtime");
        let cli = root.join("crates").join("cli");
        let _ = writeln!(out, "eistla-ir = {{ path = {:?} }}", ir.to_string_lossy());
        let _ = writeln!(
            out,
            "eistla-runtime = {{ path = {:?} }}",
            runtime.to_string_lossy()
        );
        let _ = writeln!(
            out,
            "eistla-cli = {{ path = {:?}, default-features = false }}",
            cli.to_string_lossy()
        );
    } else {
        let _ = writeln!(out, "eistla-ir = \"{VERSION}\"");
        let _ = writeln!(out, "eistla-runtime = \"{VERSION}\"");
        let _ = writeln!(
            out,
            "eistla-cli = {{ version = \"{VERSION}\", default-features = false }}"
        );
    }
    out.push_str("\n[profile.release]\nopt-level = 2\ncodegen-units = 32\n");
    out
}

fn absolutize_existing_dir(dir: &Path) -> Result<PathBuf, String> {
    let joined = if dir.is_absolute() {
        dir.to_path_buf()
    } else {
        env::current_dir()
            .map_err(|e| format!("failed to resolve current directory: {e}"))?
            .join(dir)
    };
    fs::canonicalize(&joined).map_err(|e| format!("invalid path {}: {e}", joined.display()))
}

/// Resolves the `EisTLA` workspace root for path-based AOT dependencies.
///
/// # Errors
///
/// Returns an error string if an explicit `--eistla-root` path does not exist or
/// is not a valid `EisTLA` workspace root.
pub fn discover_workspace_root(explicit: Option<&Path>) -> Result<Option<PathBuf>, String> {
    if let Some(dir) = explicit {
        let abs = absolutize_existing_dir(dir)?;
        if !is_eistla_workspace_root(&abs) {
            return Err(format!(
                "--eistla-root `{}` is not a valid EisTLA workspace root (expected crates/{{ir,runtime,cli}}/Cargo.toml)",
                abs.display()
            ));
        }
        return Ok(Some(abs));
    }
    if let Ok(env_root) = env::var("EISTLA_ROOT")
        && !env_root.trim().is_empty()
    {
        return validate_explicit_workspace_root(Path::new(env_root.trim()), "EISTLA_ROOT")
            .map(Some);
    }
    Ok(discover_workspace_root_fallback())
}

fn validate_explicit_workspace_root(raw: &Path, flag: &str) -> Result<PathBuf, String> {
    let abs = absolutize_existing_dir(raw)?;
    if !is_eistla_workspace_root(&abs) {
        return Err(format!(
            "{flag} `{}` is not a valid EisTLA workspace root (expected crates/{{ir,runtime,cli}}/Cargo.toml)",
            abs.display()
        ));
    }
    Ok(abs)
}

fn discover_workspace_root_fallback() -> Option<PathBuf> {
    if let Ok(cwd) = env::current_dir() {
        for ancestor in cwd.ancestors() {
            if is_eistla_workspace_root(ancestor) {
                return Some(fs::canonicalize(ancestor).unwrap_or_else(|_| ancestor.to_path_buf()));
            }
        }
    }
    if let Some(manifest_dir) = option_env!("CARGO_MANIFEST_DIR") {
        for ancestor in Path::new(manifest_dir).ancestors() {
            if is_eistla_workspace_root(ancestor) {
                return Some(fs::canonicalize(ancestor).unwrap_or_else(|_| ancestor.to_path_buf()));
            }
        }
    }
    None
}

fn is_eistla_workspace_root(dir: &Path) -> bool {
    dir.join("crates").join("ir").join("Cargo.toml").is_file()
        && dir
            .join("crates")
            .join("runtime")
            .join("Cargo.toml")
            .is_file()
        && dir.join("crates").join("cli").join("Cargo.toml").is_file()
}

/// Resolves the cache directory (`--cache-dir` > `$EISTLA_CACHE_DIR` > OS cache dir),
/// normalized to an absolute path against the caller's working directory.
#[must_use]
pub fn resolve_cache_dir(explicit: Option<&Path>) -> PathBuf {
    let raw = if let Some(dir) = explicit {
        dir.to_path_buf()
    } else if let Ok(dir) = env::var("EISTLA_CACHE_DIR")
        && !dir.is_empty()
    {
        PathBuf::from(dir)
    } else if let Ok(xdg) = env::var("XDG_CACHE_HOME")
        && !xdg.is_empty()
    {
        PathBuf::from(xdg).join("eistla")
    } else {
        #[cfg(target_os = "windows")]
        if let Ok(local) = env::var("LOCALAPPDATA")
            && !local.is_empty()
        {
            return absolutize_cache_path(PathBuf::from(local).join("eistla").join("cache"));
        }
        if let Ok(home) = env::var("HOME").or_else(|_| env::var("USERPROFILE"))
            && !home.is_empty()
        {
            #[cfg(target_os = "macos")]
            {
                return PathBuf::from(home)
                    .join("Library")
                    .join("Caches")
                    .join("eistla");
            }
            #[cfg(not(target_os = "macos"))]
            {
                return PathBuf::from(home).join(".cache").join("eistla");
            }
        }
        env::temp_dir().join("eistla-cache")
    };
    absolutize_cache_path(raw)
}

fn absolutize_cache_path(dir: PathBuf) -> PathBuf {
    if dir.is_absolute() {
        return dir;
    }
    if let Ok(cwd) = env::current_dir() {
        return cwd.join(dir);
    }
    dir
}

fn parse_rustc_host_triple(rustc_meta: &str) -> Option<&str> {
    rustc_meta
        .lines()
        .find_map(|line| line.strip_prefix("host:").map(str::trim))
        .filter(|s| !s.is_empty())
}

fn effective_cargo_target(rustc_meta: &str, cargo_build_target: Option<&str>) -> Option<String> {
    if let Some(triple) = cargo_build_target.map(str::trim).filter(|s| !s.is_empty()) {
        return Some(triple.to_owned());
    }
    parse_rustc_host_triple(rustc_meta).map(str::to_owned)
}

fn build_toolchain_meta(
    rustc_meta: &str,
    effective_target: Option<&str>,
    rustflags: Option<&str>,
    encoded_rustflags: Option<&str>,
) -> String {
    format!(
        "{rustc_meta}\ntarget: {}\nrustflags: {}\nencoded_rustflags: {}",
        effective_target.unwrap_or(""),
        rustflags.unwrap_or(""),
        encoded_rustflags.unwrap_or(""),
    )
}

fn query_rustc_version() -> Result<String, String> {
    let rustc = env::var_os("RUSTC").unwrap_or_else(|| "rustc".into());
    let output = Command::new(rustc)
        .arg("-vV")
        .output()
        .map_err(|e| format!("failed to run `rustc -vV`: {e}"))?;
    if !output.status.success() {
        return Err(format!("`rustc -vV` exited with status {}", output.status));
    }
    Ok(String::from_utf8_lossy(&output.stdout).into_owned())
}

fn compute_engine_digest(workspace_root: Option<&Path>) -> String {
    let mut h = Fnv1a64::new(0x517c_c1b7_2722_0a95);
    if let Ok(exe) = env::current_exe()
        && let Ok(bytes) = fs::read(exe)
    {
        h.update(b"exe");
        h.update(&(bytes.len() as u64).to_le_bytes());
        h.update(&bytes);
    }
    if let Some(root) = workspace_root {
        let mut files = Vec::new();
        for top in ["Cargo.toml", "Cargo.lock"] {
            let p = root.join(top);
            if p.is_file() {
                files.push(p);
            }
        }
        collect_engine_files(&root.join("crates"), &mut files);
        files.sort();
        for p in files {
            if let Ok(bytes) = fs::read(&p) {
                let rel = p.strip_prefix(root).unwrap_or(&p);
                let rel_s = rel.to_string_lossy();
                h.update(b"file");
                h.update(&(rel_s.len() as u64).to_le_bytes());
                h.update(rel_s.as_bytes());
                h.update(&(bytes.len() as u64).to_le_bytes());
                h.update(&bytes);
            }
        }
    }
    format!("{:016x}", h.finish())
}

fn collect_engine_files(dir: &Path, out: &mut Vec<PathBuf>) {
    let Ok(entries) = fs::read_dir(dir) else {
        return;
    };
    for entry in entries.flatten() {
        let path = entry.path();
        if path.is_dir() {
            if path.file_name().and_then(|s| s.to_str()) == Some("target") {
                continue;
            }
            collect_engine_files(&path, out);
        } else if path.is_file() {
            let ext = path.extension().and_then(|s| s.to_str());
            let is_relevant = ext == Some("rs")
                || ext == Some("proto")
                || path.file_name().and_then(|s| s.to_str()) == Some("Cargo.toml");
            if is_relevant {
                out.push(path);
            }
        }
    }
}

/// Computes a deterministic 128-bit hex cache key for a module graph, engine
/// sources/binary digest, and toolchain.
#[must_use]
pub fn compute_cache_key(
    root_module: &str,
    module_sources: &[(String, Vec<u8>)],
    extern_modules: &[&str],
    rustc_meta: &str,
    workspace_root: Option<&Path>,
    engine_digest: &str,
) -> String {
    let mut h1 = Fnv1a64::new(0xcbf2_9ce4_8422_2325);
    let mut h2 = Fnv1a64::new(0x8422_2325_cbf2_9ce4 ^ 0x9e37_79b9_7f4a_7c15);

    let mut feed_field = |tag: &[u8], bytes: &[u8]| {
        h1.update(tag);
        h1.update(&(bytes.len() as u64).to_le_bytes());
        h1.update(bytes);
        h2.update(tag);
        h2.update(&(bytes.len() as u64).to_le_bytes());
        h2.update(bytes);
    };

    feed_field(b"ver", VERSION.as_bytes());
    feed_field(b"engine", engine_digest.as_bytes());
    feed_field(b"root", root_module.as_bytes());
    feed_field(b"rustc", rustc_meta.as_bytes());
    if let Some(ws) = workspace_root {
        feed_field(b"ws", ws.to_string_lossy().as_bytes());
    } else {
        feed_field(b"ws", b"<crates.io>");
    }

    let mut exts: Vec<&str> = extern_modules.to_vec();
    exts.sort_unstable();
    for ext in exts {
        feed_field(b"ext", ext.as_bytes());
    }
    for (name, bytes) in module_sources {
        feed_field(b"mod_name", name.as_bytes());
        feed_field(b"mod_src", bytes);
    }

    format!("{:016x}{:016x}", h1.finish(), h2.finish())
}

struct Fnv1a64(u64);

impl Fnv1a64 {
    fn new(seed: u64) -> Self {
        Self(seed)
    }

    fn update(&mut self, bytes: &[u8]) {
        for &b in bytes {
            self.0 ^= u64::from(b);
            self.0 = self.0.wrapping_mul(0x0100_0000_01b3);
        }
    }

    fn finish(self) -> u64 {
        let mut x = self.0;
        x ^= x >> 30;
        x = x.wrapping_mul(0xbf58_476d_1ce4_e5b9);
        x ^= x >> 27;
        x = x.wrapping_mul(0x94d0_49bb_1331_11eb);
        x ^ (x >> 31)
    }
}

#[cfg(test)]
mod tests {
    use std::path::PathBuf;

    use super::{
        CliMode, WrapperFlags, compute_cache_key, discover_workspace_root, parse_cli_mode,
        parse_spec_tool_args, render_generated_cargo_toml, strip_wrapper_flags,
    };

    fn args(items: &[&str]) -> Vec<String> {
        items.iter().map(|s| (*s).to_owned()).collect()
    }

    #[test]
    fn strip_wrapper_flags_preserves_tlc_and_cluster_flags() {
        let input = args(&[
            "--aot",
            "-config",
            "DieHard.cfg",
            "--cache-dir",
            "/tmp/eistla-cache",
            "-workers",
            "4",
            "-simulate",
            "num=10",
            "--extern-module=TraceData",
            "--no-cache",
            "DieHard.tla",
        ]);
        let (wrapper, tlc) = strip_wrapper_flags(&input).expect("strip ok");
        assert_eq!(
            wrapper,
            WrapperFlags {
                aot: true,
                no_cache: true,
                cache_dir: Some(PathBuf::from("/tmp/eistla-cache")),
                eistla_root: None,
                modules: Vec::new(),
                extern_modules: vec!["TraceData".to_owned()],
            }
        );
        assert_eq!(
            tlc,
            args(&[
                "-config",
                "DieHard.cfg",
                "-workers",
                "4",
                "-simulate",
                "num=10",
                "DieHard.tla",
            ])
        );
    }

    #[test]
    fn strip_wrapper_flags_rejects_empty_eq_values() {
        assert!(strip_wrapper_flags(&args(&["--cache-dir=", "A.tla"])).is_err());
        assert!(strip_wrapper_flags(&args(&["--eistla-root=", "A.tla"])).is_err());
        assert!(strip_wrapper_flags(&args(&["--extern-module=", "A.tla"])).is_err());
    }

    #[test]
    fn parse_cli_mode_routes_subcommands_and_default_check() {
        assert_eq!(parse_cli_mode(&[]).unwrap(), CliMode::Help);
        assert_eq!(
            parse_cli_mode(&args(&["--version"])).unwrap(),
            CliMode::Version
        );
        assert!(matches!(
            parse_cli_mode(&args(&["codegen", "--spec", "A.tla"])).unwrap(),
            CliMode::Codegen(_)
        ));
        assert!(matches!(
            parse_cli_mode(&args(&["build", "--spec", "A.tla"])).unwrap(),
            CliMode::Build(_)
        ));
        assert!(matches!(
            parse_cli_mode(&args(&["check", "--aot", "DieHard.tla"])).unwrap(),
            CliMode::Check {
                wrapper: WrapperFlags { aot: true, .. },
                ..
            }
        ));
        assert!(matches!(
            parse_cli_mode(&args(&["-config", "DieHard.cfg", "DieHard.tla"])).unwrap(),
            CliMode::Check {
                wrapper: WrapperFlags { aot: false, .. },
                ..
            }
        ));
    }

    #[test]
    fn spec_tool_args_supports_eq_syntax_and_help() {
        let parsed = parse_spec_tool_args(
            &args(&[
                "--spec=examples/MCConsensus.tla",
                "--out=/tmp/out.rs",
                "--module=examples/Consensus.tla",
                "--extern-module=TraceData",
            ]),
            true,
            false,
        )
        .expect("parse eq args");
        assert!(!parsed.help);
        assert_eq!(parsed.spec, Some(PathBuf::from("examples/MCConsensus.tla")));
        assert_eq!(parsed.out, Some(PathBuf::from("/tmp/out.rs")));
        assert_eq!(
            parsed.modules,
            vec![PathBuf::from("examples/Consensus.tla")]
        );
        assert_eq!(parsed.extern_modules, vec!["TraceData".to_owned()]);

        let help = parse_spec_tool_args(&args(&["--help"]), true, false).expect("help ok");
        assert!(help.help);
    }

    #[test]
    fn invalid_explicit_eistla_root_errors_instead_of_falling_back() {
        let err = discover_workspace_root(Some(
            PathBuf::from("/tmp/nonexistent_eistla_root_xyz").as_path(),
        ))
        .expect_err("must reject invalid --eistla-root");
        assert!(err.contains("invalid path") || err.contains("not a valid EisTLA workspace root"));
    }

    #[test]
    fn cache_key_changes_when_module_source_engine_or_extern_changes() {
        let base = compute_cache_key(
            "DieHard",
            &[(
                "DieHard".to_owned(),
                b"---- MODULE DieHard ----\n====".to_vec(),
            )],
            &[],
            "rustc 1.93.0",
            None,
            "eng1",
        );
        let same = compute_cache_key(
            "DieHard",
            &[(
                "DieHard".to_owned(),
                b"---- MODULE DieHard ----\n====".to_vec(),
            )],
            &[],
            "rustc 1.93.0",
            None,
            "eng1",
        );
        assert_eq!(base, same);

        let modified = compute_cache_key(
            "DieHard",
            &[(
                "DieHard".to_owned(),
                b"---- MODULE DieHard ----\nx == 1\n====".to_vec(),
            )],
            &[],
            "rustc 1.93.0",
            None,
            "eng1",
        );
        assert_ne!(base, modified);

        let with_ext = compute_cache_key(
            "DieHard",
            &[(
                "DieHard".to_owned(),
                b"---- MODULE DieHard ----\n====".to_vec(),
            )],
            &["TraceData"],
            "rustc 1.93.0",
            None,
            "eng1",
        );
        assert_ne!(base, with_ext);

        let diff_eng = compute_cache_key(
            "DieHard",
            &[(
                "DieHard".to_owned(),
                b"---- MODULE DieHard ----\n====".to_vec(),
            )],
            &[],
            "rustc 1.93.0",
            None,
            "eng2",
        );
        assert_ne!(base, diff_eng);
    }

    #[test]
    fn generated_cargo_toml_renders_workspace_paths_or_versions() {
        let with_ws = render_generated_cargo_toml(
            "eistla_spec_abc",
            "eistla_spec_abc",
            Some(PathBuf::from("/opt/eistla").as_path()),
        );
        assert!(with_ws.contains("[workspace]"));
        assert!(with_ws.contains("name = \"eistla_spec_abc\""));
        assert!(with_ws.contains("eistla-ir = { path = \"/opt/eistla/crates/ir\" }"));
        assert!(with_ws.contains(
            "eistla-cli = { path = \"/opt/eistla/crates/cli\", default-features = false }"
        ));

        let without_ws = render_generated_cargo_toml("eistla_spec_abc", "eistla_spec_abc", None);
        assert!(without_ws.contains("eistla-ir = \""));
        assert!(without_ws.contains("default-features = false"));
        assert!(without_ws.contains("opt-level = 2"));
    }

    #[cfg(not(eistla_bazel))]
    #[test]
    #[allow(clippy::too_many_lines)]
    fn cargo_aot_compiles_reserved_module_name_runs_and_hits_cache() {
        use std::fs;

        let manifest_dir = PathBuf::from(env!("CARGO_MANIFEST_DIR"));
        let root = manifest_dir
            .ancestors()
            .nth(2)
            .expect("workspace root")
            .to_path_buf();
        let examples = root.join("examples");

        let tmp_guard = super::TempDirGuard::create("eistla_aot_int").expect("temp dir");
        let tmp_cache = tmp_guard.path().join("cache");

        let aot_args = vec![
            "--aot".to_owned(),
            "--cache-dir".to_owned(),
            tmp_cache.to_string_lossy().into_owned(),
            "--eistla-root".to_owned(),
            root.to_string_lossy().into_owned(),
            "-config".to_owned(),
            examples.join("DieHard.cfg").to_string_lossy().into_owned(),
            examples.join("DieHard.tla").to_string_lossy().into_owned(),
        ];
        let code1 = super::run_main(&aot_args);
        assert_eq!(code1, 12);

        let bins_dir = tmp_cache.join("bins");
        let entries: Vec<_> = fs::read_dir(&bins_dir)
            .expect("bins dir created")
            .filter_map(Result::ok)
            .collect();
        assert_eq!(entries.len(), 1);
        let bin_path = entries[0]
            .path()
            .join(format!("DieHard{}", std::env::consts::EXE_SUFFIX));
        let mtime1 = fs::metadata(&bin_path)
            .and_then(|m| m.modified())
            .expect("binary mtime");

        let code2 = super::run_main(&aot_args);
        assert_eq!(code2, 12);
        let mtime2 = fs::metadata(&bin_path)
            .and_then(|m| m.modified())
            .expect("binary mtime after cache hit");
        assert_eq!(mtime1, mtime2);

        // Verify reserved Cargo target names like `build.tla` compile & run cleanly,
        // and `eistla codegen` discovers multi-module siblings automatically.
        let spec_dir = tmp_guard.path().join("reserved");
        fs::create_dir_all(&spec_dir).unwrap();
        fs::write(
            spec_dir.join("build.tla"),
            "---- MODULE build ----\nVARIABLE x\nInit == x = 0\nNext == x' = x\n====\n",
        )
        .unwrap();
        fs::write(spec_dir.join("build.cfg"), "INIT Init\nNEXT Next\n").unwrap();
        let reserved_args = vec![
            "--aot".to_owned(),
            "--cache-dir".to_owned(),
            tmp_cache.to_string_lossy().into_owned(),
            "--eistla-root".to_owned(),
            root.to_string_lossy().into_owned(),
            "-deadlock".to_owned(),
            spec_dir.join("build.tla").to_string_lossy().into_owned(),
        ];
        assert_eq!(super::run_main(&reserved_args), 0);

        // Verify single-file in-file submodule + RecFunc + LET INSTANCE compiles & runs via `--aot`
        // without requiring `<Sub>.tla` on disk in `ensure_aot_binary`.
        let sub_dir = tmp_guard.path().join("in_file_sub");
        fs::create_dir_all(&sub_dir).unwrap();
        fs::write(
            sub_dir.join("FramedAot.tla"),
            "\
Preamble prose ? ;
---- MODULE FramedAot ----
EXTENDS Naturals
VARIABLE x
ASSUME Aok == 1 = 1
THEOREM Tok == 2 = 2
  PROOF OBVIOUS
---- MODULE InnerSub ----
AddTen(v) == v + 10
====
I == INSTANCE InnerSub
Fact[n \\in Nat] == IF n = 0 THEN 1 ELSE n * Fact[n - 1]
Init == Aok /\\ x = 0
Next == x < 2 /\\ x' = x + 1
Inv == Fact[3] = 6 /\\ I!AddTen(x) >= 10
====
Trailing prose ? ;
",
        )
        .unwrap();
        fs::write(
            sub_dir.join("FramedAot.cfg"),
            "INIT Init\nNEXT Next\nINVARIANT Inv\n",
        )
        .unwrap();
        let framed_args = vec![
            "--aot".to_owned(),
            "--cache-dir".to_owned(),
            tmp_cache.to_string_lossy().into_owned(),
            "--eistla-root".to_owned(),
            root.to_string_lossy().into_owned(),
            "-deadlock".to_owned(),
            sub_dir.join("FramedAot.tla").to_string_lossy().into_owned(),
        ];
        assert_eq!(super::run_main(&framed_args), 0);

        let out_rs = tmp_guard.path().join("MCConsensus.rs");
        let codegen_args = vec![
            "codegen".to_owned(),
            "--spec".to_owned(),
            examples
                .join("MCConsensus.tla")
                .to_string_lossy()
                .into_owned(),
            "--out".to_owned(),
            out_rs.to_string_lossy().into_owned(),
        ];
        assert_eq!(super::run_main(&codegen_args), 0);
        assert!(out_rs.is_file());
    }

    #[test]
    fn round2_fixes_help_eq_flags_cache_dir_target_and_eistla_root() {
        // `--help` after `--aot` / `check` and `-o=...`
        assert_eq!(
            parse_cli_mode(&args(&["--aot", "--help"])).unwrap(),
            CliMode::Help
        );
        assert_eq!(
            parse_cli_mode(&args(&["check", "-config", "x.cfg", "-h"])).unwrap(),
            CliMode::Help
        );
        let parsed = parse_spec_tool_args(&args(&["--spec=A.tla", "-o=/tmp/out"]), false, true)
            .expect("parse -o=");
        assert_eq!(parsed.out, Some(PathBuf::from("/tmp/out")));

        // Relative `--cache-dir` resolves to absolute path
        let rel_cache = super::resolve_cache_dir(Some(std::path::Path::new("rel_cache_r2")));
        assert!(rel_cache.is_absolute(), "cache dir must be absolute");
        assert!(rel_cache.ends_with("rel_cache_r2"));

        // `CARGO_BUILD_TARGET` changes cache key
        let rustc = "rustc 1.93.0\nhost: aarch64-apple-darwin";
        let host_meta = super::build_toolchain_meta(
            rustc,
            super::effective_cargo_target(rustc, None).as_deref(),
            None,
            None,
        );
        let cross_meta = super::build_toolchain_meta(
            rustc,
            super::effective_cargo_target(rustc, Some("x86_64-unknown-linux-gnu")).as_deref(),
            None,
            None,
        );
        assert_ne!(host_meta, cross_meta);

        // Explicit invalid EISTLA_ROOT helper rejects instead of falling back
        let bad_root = super::validate_explicit_workspace_root(
            std::path::Path::new("/tmp/no_such_eistla_r2"),
            "EISTLA_ROOT",
        )
        .expect_err("must reject invalid EISTLA_ROOT");
        assert!(bad_root.contains("EISTLA_ROOT") || bad_root.contains("invalid path"));
    }

    #[cfg(not(eistla_bazel))]
    #[test]
    #[allow(clippy::too_many_lines)]
    fn cargo_aot_inline_spec_and_constraint_exit_streaming() {
        use std::fs;

        let manifest_dir = PathBuf::from(env!("CARGO_MANIFEST_DIR"));
        let root = manifest_dir
            .ancestors()
            .nth(2)
            .expect("workspace root")
            .to_path_buf();
        let tmp_guard = super::TempDirGuard::create("eistla_aot_m21_i5").expect("temp dir");
        let tmp_cache = tmp_guard.path().join("cache");
        let spec_dir = tmp_guard.path().join("specs");
        fs::create_dir_all(&spec_dir).unwrap();

        fs::write(
            spec_dir.join("InlineSpecViolFirst.tla"),
            "\
---- MODULE InlineSpecViolFirst ----
EXTENDS Naturals, TLC
VARIABLE x
Init == x = 0
Spec == Init /\\ [][(x = 1 /\\ ((x' = 2) \\/ (TLCSet(\"exit\", TRUE) /\\ x' = 3))) \\/ (x = 0 /\\ x' = 1)]_x
Inv == x < 2
====
",
        )
        .unwrap();
        fs::write(
            spec_dir.join("InlineSpecViolFirst.cfg"),
            "SPECIFICATION Spec\nINVARIANT Inv\nCHECK_DEADLOCK FALSE\n",
        )
        .unwrap();
        let code_vf = super::run_main(&[
            "--aot".to_owned(),
            "--cache-dir".to_owned(),
            tmp_cache.to_string_lossy().into_owned(),
            "--eistla-root".to_owned(),
            root.to_string_lossy().into_owned(),
            spec_dir
                .join("InlineSpecViolFirst.tla")
                .to_string_lossy()
                .into_owned(),
        ]);
        assert_eq!(code_vf, 12);

        fs::write(
            spec_dir.join("InlineSpecExitWithViol.tla"),
            "\
---- MODULE InlineSpecExitWithViol ----
EXTENDS Naturals, TLC
VARIABLE x
Init == x = 0
Spec == Init /\\ [][IF x = 1 THEN TLCSet(\"exit\", TRUE) /\\ x' = 2 ELSE x < 10 /\\ x' = x + 1]_x
Inv == x < 2
====
",
        )
        .unwrap();
        fs::write(
            spec_dir.join("InlineSpecExitWithViol.cfg"),
            "SPECIFICATION Spec\nINVARIANT Inv\nCHECK_DEADLOCK FALSE\n",
        )
        .unwrap();
        let code_ev = super::run_main(&[
            "--aot".to_owned(),
            "--cache-dir".to_owned(),
            tmp_cache.to_string_lossy().into_owned(),
            "--eistla-root".to_owned(),
            root.to_string_lossy().into_owned(),
            spec_dir
                .join("InlineSpecExitWithViol.tla")
                .to_string_lossy()
                .into_owned(),
        ]);
        assert_eq!(code_ev, 0);

        fs::write(
            spec_dir.join("ConstraintExitWithViol.tla"),
            "\
---- MODULE ConstraintExitWithViol ----
EXTENDS Naturals, TLC
VARIABLE x
Init == x = 0
Next == IF x = 1 THEN TLCSet(\"exit\", TRUE) /\\ x' = 2 ELSE x' = x + 1
Inv == x < 2
C == x >= 0
AC == x' >= 0
====
",
        )
        .unwrap();
        fs::write(
            spec_dir.join("c_exit.cfg"),
            "INIT Init\nNEXT Next\nINVARIANT Inv\nCONSTRAINT C\nCHECK_DEADLOCK FALSE\n",
        )
        .unwrap();
        fs::write(
            spec_dir.join("ac_exit.cfg"),
            "INIT Init\nNEXT Next\nINVARIANT Inv\nACTION_CONSTRAINT AC\nCHECK_DEADLOCK FALSE\n",
        )
        .unwrap();
        for cfg in ["c_exit.cfg", "ac_exit.cfg"] {
            let code = super::run_main(&[
                "--aot".to_owned(),
                "--cache-dir".to_owned(),
                tmp_cache.to_string_lossy().into_owned(),
                "--eistla-root".to_owned(),
                root.to_string_lossy().into_owned(),
                "-config".to_owned(),
                spec_dir.join(cfg).to_string_lossy().into_owned(),
                spec_dir
                    .join("ConstraintExitWithViol.tla")
                    .to_string_lossy()
                    .into_owned(),
            ]);
            assert_eq!(code, 0, "AOT {cfg} expected rc=0");
        }

        // SingleTrInvAndAP, FilteredTrAP, ActionPropErrThenInv, and DupTargetActionProp
        // across both HIR and AOT.
        fs::write(
            spec_dir.join("SingleTrInvAndAP.tla"),
            "\
---- MODULE SingleTrInvAndAP ----
EXTENDS Naturals
VARIABLE x
Init == x = 0
Next == x' = 1
Inv == x = 0
AP == [][x' # 1]_x
====
",
        )
        .unwrap();
        fs::write(
            spec_dir.join("SingleTrInvAndAP.cfg"),
            "INIT Init\nNEXT Next\nINVARIANT Inv\nPROPERTY AP\nCHECK_DEADLOCK FALSE\n",
        )
        .unwrap();

        fs::write(
            spec_dir.join("FilteredTrAPPassInv.tla"),
            "\
---- MODULE FilteredTrAPPassInv ----
EXTENDS Naturals
VARIABLE x
Init == x = 0
Next == x' = 1
C == x = 0
Inv == x >= 0
AP == [][x' # 1]_x
====
",
        )
        .unwrap();
        fs::write(
            spec_dir.join("FilteredTrAPPassInv.cfg"),
            "INIT Init\nNEXT Next\nCONSTRAINT C\nINVARIANT Inv\nPROPERTY AP\nCHECK_DEADLOCK FALSE\n",
        )
        .unwrap();

        fs::write(
            spec_dir.join("ActionPropErrThenInv.tla"),
            "\
---- MODULE ActionPropErrThenInv ----
EXTENDS Naturals
VARIABLE x
Init == x = 0
Next == x' = 1
Inv == x = 0
AP == [][(1 \\div 0) = 0]_x
====
",
        )
        .unwrap();
        fs::write(
            spec_dir.join("ActionPropErrThenInv.cfg"),
            "INIT Init\nNEXT Next\nINVARIANT Inv\nPROPERTY AP\nCHECK_DEADLOCK FALSE\n",
        )
        .unwrap();

        // P1=0 -> C=2 passes AP; P2=1 -> C=2 violates AP even though C=2 is already in fpset/dup_cache.
        fs::write(
            spec_dir.join("DupTargetActionProp.tla"),
            "\
---- MODULE DupTargetActionProp ----
EXTENDS Naturals
VARIABLE x
Init == x \\in {0, 1}
Next == (x = 0 /\\ x' = 2) \\/ (x = 1 /\\ x' = 2)
Inv == x >= 0
AP == [][x = 1 => x' # 2]_x
====
",
        )
        .unwrap();
        fs::write(
            spec_dir.join("DupTargetActionProp.cfg"),
            "INIT Init\nNEXT Next\nINVARIANT Inv\nPROPERTY AP\nCHECK_DEADLOCK FALSE\n",
        )
        .unwrap();

        for (mod_name, expected_rc) in [
            ("SingleTrInvAndAP", 12),
            ("FilteredTrAPPassInv", 13),
            ("ActionPropErrThenInv", 12),
            ("DupTargetActionProp", 13),
        ] {
            let tla_arg = spec_dir
                .join(format!("{mod_name}.tla"))
                .to_string_lossy()
                .into_owned();
            let hir_rc = super::run_main(std::slice::from_ref(&tla_arg));
            assert_eq!(hir_rc, expected_rc, "HIR {mod_name} expected {expected_rc}");
            let aot_rc = super::run_main(&[
                "--aot".to_owned(),
                "--cache-dir".to_owned(),
                tmp_cache.to_string_lossy().into_owned(),
                "--eistla-root".to_owned(),
                root.to_string_lossy().into_owned(),
                tla_arg,
            ]);
            assert_eq!(aot_rc, expected_rc, "AOT {mod_name} expected {expected_rc}");
        }
    }

    #[cfg(not(eistla_bazel))]
    #[test]
    #[allow(clippy::too_many_lines)]
    fn m2_2_2_r2_hir_aot_simulate_javatime_action_and_init_trace_parity() {
        use std::fs;

        let manifest_dir = PathBuf::from(env!("CARGO_MANIFEST_DIR"));
        let root = manifest_dir
            .ancestors()
            .nth(2)
            .expect("workspace root")
            .to_path_buf();
        let tmp_guard = super::TempDirGuard::create("eistla_aot_m222_r2").expect("temp dir");
        let tmp_cache = tmp_guard.path().join("cache");
        let spec_dir = tmp_guard.path().join("specs");
        fs::create_dir_all(&spec_dir).unwrap();

        // 1. JavaTime 0-ary constant caching + Init Trace + single-disjunct Next == StepA + TLCGet("action")'
        fs::write(
            spec_dir.join("M222R2Parity.tla"),
            "\
---- MODULE M222R2Parity ----
EXTENDS Integers, Sequences, TLC, TLCExt
VARIABLE x, a

ToTime == JavaTime
ToStr == \"t-\" \\o ToString(JavaTime)
ToTime1(arg) == JavaTime

ASSUME ToTime = ToTime /\\ ToStr = ToStr

Init ==
    /\\ x = 0
    /\\ Len(Trace) = 1
    /\\ Trace[1].x = 0
    /\\ a = \"\"

StepA ==
    /\\ x < 2
    /\\ x' = x + 1
    /\\ a' = TLCGet(\"action\")'.name

Next == StepA

Inv ==
    /\\ ToTime = ToTime
    /\\ ToStr = ToStr
    /\\ (x = 0 => TLCGet(\"action\").name = \"Initial predicate\")
    /\\ (x > 0 => (TLCGet(\"action\").name = \"StepA\" /\\ a = \"StepA\"))

AC == TLCGet(\"action\")'.name = \"StepA\"
====
",
        )
        .unwrap();
        fs::write(
            spec_dir.join("M222R2Parity.cfg"),
            "INIT Init\nNEXT Next\nINVARIANT Inv\nACTION_CONSTRAINT AC\nCHECK_DEADLOCK FALSE\n",
        )
        .unwrap();

        // 2. -simulate multi-disjunct Next == StepA \/ Stay + ACTION_CONSTRAINT + Inv
        fs::write(
            spec_dir.join("M222R2Sim.tla"),
            "\
---- MODULE M222R2Sim ----
EXTENDS Integers, TLC
VARIABLE x

Init == x = 0
StepA == x < 2 /\\ x' = x + 1
Stay == x' = x
Next == StepA \\/ Stay

Inv == TLCGet(\"action\").name \\in {\"Initial predicate\", \"StepA\", \"Stay\"}
AC == TLCGet(\"action\")'.name \\in {\"StepA\", \"Stay\"}
====
",
        )
        .unwrap();
        fs::write(
            spec_dir.join("M222R2Sim.cfg"),
            "INIT Init\nNEXT Next\nINVARIANT Inv\nACTION_CONSTRAINT AC\nCHECK_DEADLOCK FALSE\n",
        )
        .unwrap();

        // 3. IncompleteStates-style non-boolean Trace in Init must still fail with exit 75.
        fs::write(
            spec_dir.join("M222R2Incomplete.tla"),
            "\
---- MODULE M222R2Incomplete ----
EXTENDS TLCExt
VARIABLE u, v
Init == u = 42 /\\ Trace /\\ v = 23
Next == u' = u /\\ v' = v
====
",
        )
        .unwrap();
        fs::write(
            spec_dir.join("M222R2Incomplete.cfg"),
            "INIT Init\nNEXT Next\n",
        )
        .unwrap();

        for (mod_name, extra_args, want_rc) in [
            ("M222R2Parity", Vec::new(), 0),
            (
                "M222R2Parity",
                vec![
                    "-simulate".to_owned(),
                    "num=4".to_owned(),
                    "-depth".to_owned(),
                    "4".to_owned(),
                ],
                0,
            ),
            (
                "M222R2Sim",
                vec![
                    "-simulate".to_owned(),
                    "num=5".to_owned(),
                    "-depth".to_owned(),
                    "5".to_owned(),
                ],
                0,
            ),
            ("M222R2Incomplete", Vec::new(), 75),
        ] {
            let tla_arg = spec_dir
                .join(format!("{mod_name}.tla"))
                .to_string_lossy()
                .into_owned();
            let mut hir_args = extra_args.clone();
            hir_args.push(tla_arg.clone());
            assert_eq!(
                super::run_main(&hir_args),
                want_rc,
                "HIR {mod_name} ({extra_args:?})"
            );

            let mut aot_args = vec![
                "--aot".to_owned(),
                "--cache-dir".to_owned(),
                tmp_cache.to_string_lossy().into_owned(),
                "--eistla-root".to_owned(),
                root.to_string_lossy().into_owned(),
            ];
            aot_args.extend(extra_args.clone());
            aot_args.push(tla_arg);
            assert_eq!(
                super::run_main(&aot_args),
                want_rc,
                "AOT {mod_name} ({extra_args:?})"
            );
        }
    }

    #[cfg(not(eistla_bazel))]
    #[test]
    #[allow(clippy::too_many_lines)]
    fn m2_2_2_r3_aot_enabled_action_trace_replay_and_postcondition_stats() {
        use eistla_ir::{CheckOutcome, RunConfig, RunMode, Violation};
        use eistla_runtime::{HirEvaluator, RuntimeContext, run_bfs};
        use std::fs;
        use std::process::Command;
        use std::sync::Arc;

        let manifest_dir = PathBuf::from(env!("CARGO_MANIFEST_DIR"));
        let root = manifest_dir
            .ancestors()
            .nth(2)
            .expect("workspace root")
            .to_path_buf();
        let tmp_guard = super::TempDirGuard::create("eistla_aot_m222_r3").expect("temp dir");
        let tmp_cache = tmp_guard.path().join("cache");
        let spec_dir = tmp_guard.path().join("specs");
        fs::create_dir_all(&spec_dir).unwrap();

        // 1a. Compiled AOT ENABLED + TLCGet("action")'
        fs::write(
            spec_dir.join("EnabledAct.tla"),
            "\
---- MODULE EnabledAct ----
EXTENDS Integers, TLC
VARIABLE x, seen

Init == x = 0 /\\ seen = \"\"
Other == x = 0 /\\ x' = 1 /\\ seen' = seen
StepA == x = 0 /\\ ENABLED Other /\\ x' = 1 /\\ seen' = TLCGet(\"action\")'.name
Next == StepA
Inv == x = 1 => seen = \"StepA\"
====
",
        )
        .unwrap();
        fs::write(
            spec_dir.join("EnabledAct.cfg"),
            "INIT Init\nNEXT Next\nINVARIANT Inv\nCHECK_DEADLOCK FALSE\n",
        )
        .unwrap();

        // 1b. Dynamic eval_hir_dyn AOT ENABLED (higher-order LAMBDA) + TLCGet("action")'
        fs::write(
            spec_dir.join("EnabledDynAct.tla"),
            "\
---- MODULE EnabledDynAct ----
EXTENDS Integers, TLC
VARIABLE x, seen

Apply(P(_)) == P(0)
Init == x = 0 /\\ seen = \"\"
Other == x = 0 /\\ x' = 1 /\\ seen' = seen
StepB == x = 0 /\\ Apply(LAMBDA k : ENABLED Other) /\\ x' = 1 /\\ seen' = TLCGet(\"action\")'.name
Next == StepB
Inv == x = 1 => seen = \"StepB\"
====
",
        )
        .unwrap();
        fs::write(
            spec_dir.join("EnabledDynAct.cfg"),
            "INIT Init\nNEXT Next\nINVARIANT Inv\nCHECK_DEADLOCK FALSE\n",
        )
        .unwrap();

        // 2a. IsolateInit: Init & Next both read Trace
        fs::write(
            spec_dir.join("IsolateInit.tla"),
            "\
---- MODULE IsolateInit ----
EXTENDS Integers, Sequences, TLCExt
VARIABLE u, v

Init == u = 42 /\\ Len(Trace) = 1 /\\ v \\in {1, 2}
Next == u < 43 /\\ Len(Trace) = 1 /\\ u' = u + 1 /\\ v' = v
====
",
        )
        .unwrap();
        fs::write(
            spec_dir.join("IsolateInit.cfg"),
            "INIT Init\nNEXT Next\nCHECK_DEADLOCK FALSE\n",
        )
        .unwrap();

        // 2b. InitTraceBreaksInvAot: Init reads Trace; Inv checks Trace at depths 0 and 1
        fs::write(
            spec_dir.join("InitTraceBreaksInvAot.tla"),
            "\
---- MODULE InitTraceBreaksInvAot ----
EXTENDS Integers, Sequences, TLCExt
VARIABLE x

Init == x = 0 /\\ Len(Trace) = 1
Next == x = 0 /\\ x' = 1
Inv == IF x = 0 THEN Len(Trace) = 1
       ELSE Len(Trace) = 2 /\\ Trace[1] = [x |-> 0] /\\ Trace[2] = [x |-> 1]
====
",
        )
        .unwrap();
        fs::write(
            spec_dir.join("InitTraceBreaksInvAot.cfg"),
            "INIT Init\nNEXT Next\nINVARIANT Inv\nCHECK_DEADLOCK FALSE\n",
        )
        .unwrap();

        // 2c. InitTraceViol: Init reads Trace and Inv deliberately fails at x = 1
        fs::write(
            spec_dir.join("InitTraceViol.tla"),
            "\
---- MODULE InitTraceViol ----
EXTENDS Integers, Sequences, TLCExt
VARIABLE x

Init == x = 0 /\\ Len(Trace) = 1
Next == x = 0 /\\ x' = 1
Inv == x = 0
====
",
        )
        .unwrap();
        fs::write(
            spec_dir.join("InitTraceViol.cfg"),
            "INIT Init\nNEXT Next\nINVARIANT Inv\nCHECK_DEADLOCK FALSE\n",
        )
        .unwrap();

        // 2d. NextTraceBreaksAot: Next reads Trace at multiple depths
        fs::write(
            spec_dir.join("NextTraceBreaksAot.tla"),
            "\
---- MODULE NextTraceBreaksAot ----
EXTENDS Integers, Sequences, TLCExt
VARIABLE x

Init == x = 0
Next == x < 2 /\\ Len(Trace) = x + 1 /\\ x' = x + 1
Inv == Len(Trace) = x + 1
====
",
        )
        .unwrap();
        fs::write(
            spec_dir.join("NextTraceBreaksAot.cfg"),
            "INIT Init\nNEXT Next\nINVARIANT Inv\nCHECK_DEADLOCK FALSE\n",
        )
        .unwrap();

        // 3. POSTCONDITION seeing non-zero distinct / diameter / stats
        fs::write(
            spec_dir.join("PostStatsBfs.tla"),
            "\
---- MODULE PostStatsBfs ----
EXTENDS Integers, TLC
VARIABLE x

Init == x = 0
Next == x < 2 /\\ x' = x + 1
Post == TLCGet(\"distinct\") = 3 /\\ TLCGet(\"diameter\") = 3 /\\ TLCGet(\"stats\").diameter = 3
====
",
        )
        .unwrap();
        fs::write(
            spec_dir.join("PostStatsBfs.cfg"),
            "INIT Init\nNEXT Next\nPOSTCONDITION Post\nCHECK_DEADLOCK FALSE\n",
        )
        .unwrap();

        fs::write(
            spec_dir.join("PostStatsSim.tla"),
            "\
---- MODULE PostStatsSim ----
EXTENDS Integers, TLC
VARIABLE x

Init == x = 0
Next == x < 2 /\\ x' = x + 1
Post == TLCGet(\"distinct\") > 0 /\\ TLCGet(\"diameter\") = 3 /\\ TLCGet(\"stats\").diameter = 3 /\\ TLCGet(\"stats\").traces = 4
====
",
        )
        .unwrap();
        fs::write(
            spec_dir.join("PostStatsSim.cfg"),
            "INIT Init\nNEXT Next\nPOSTCONDITION Post\nCHECK_DEADLOCK FALSE\n",
        )
        .unwrap();

        // Verify HIR & AOT exit codes for all specs (plus -simulate for PostStatsSim).
        let matrix: &[(&str, &[&str], i32)] = &[
            ("EnabledAct", &[], 0),
            ("EnabledDynAct", &[], 0),
            ("IsolateInit", &[], 0),
            ("InitTraceBreaksInvAot", &[], 0),
            ("InitTraceViol", &[], 12),
            ("NextTraceBreaksAot", &[], 0),
            ("PostStatsBfs", &[], 0),
            ("PostStatsSim", &["-simulate", "num=4", "-depth", "5"], 0),
        ];

        for &(mod_name, extra_args, want_rc) in matrix {
            let tla_arg = spec_dir
                .join(format!("{mod_name}.tla"))
                .to_string_lossy()
                .into_owned();
            let mut hir_args: Vec<String> = extra_args.iter().map(|s| (*s).to_owned()).collect();
            hir_args.push(tla_arg.clone());
            assert_eq!(
                super::run_main(&hir_args),
                want_rc,
                "HIR {mod_name} ({extra_args:?}) exit code"
            );

            let compiled_bin = super::ensure_aot_binary(
                &spec_dir,
                mod_name,
                &[],
                Some(&tmp_cache),
                Some(&root),
                false,
            )
            .unwrap_or_else(|e| {
                panic!("ensure_aot_binary {mod_name} failed: {}", e.into_message())
            });
            let mut cmd_args: Vec<String> = extra_args.iter().map(|s| (*s).to_owned()).collect();
            cmd_args.push(tla_arg);
            let output = Command::new(&compiled_bin)
                .args(&cmd_args)
                .output()
                .expect("run compiled AOT binary");
            let rc = output.status.code().unwrap_or(-1);
            let stdout = String::from_utf8_lossy(&output.stdout);
            let stderr = String::from_utf8_lossy(&output.stderr);
            assert_eq!(
                rc, want_rc,
                "AOT {mod_name} ({extra_args:?}) exit code; stdout={stdout}\nstderr={stderr}"
            );

            match mod_name {
                "IsolateInit" => {
                    assert!(
                        stdout.contains("4 states generated, 4 distinct states found"),
                        "AOT IsolateInit must report 4 states & 4 distinct, got:\n{stdout}"
                    );
                }
                "InitTraceBreaksInvAot" => {
                    assert!(
                        stdout.contains("2 states generated, 2 distinct states found"),
                        "AOT InitTraceBreaksInvAot must report 2 states & 2 distinct, got:\n{stdout}"
                    );
                }
                "InitTraceViol" => {
                    let combined = format!("{stdout}\n{stderr}");
                    assert!(
                        combined.contains("State 1: <Initial predicate>")
                            && combined.contains("State 2: <Next"),
                        "AOT InitTraceViol must print State 1 Initial predicate + State 2 Next, got:\n{combined}"
                    );
                }
                "NextTraceBreaksAot" => {
                    assert!(
                        stdout.contains("3 states generated, 3 distinct states found"),
                        "AOT NextTraceBreaksAot must report 3 states & 3 distinct, got:\n{stdout}"
                    );
                }
                _ => {}
            }
        }

        // Also assert exact HIR BFS state counts and counterexample traces for the 3 Trace cases.
        let make_bfs_cfg = |mod_name: &str| RunConfig {
            mode: RunMode::Check,
            workers: 1,
            seed: 1,
            fp_index: 1,
            check_deadlock: false,
            tool_mode: false,
            lncheck: "final".to_owned(),
            cluster: None,
            work_dir: spec_dir.clone(),
            config_path: spec_dir.join(format!("{mod_name}.cfg")),
            root_module: mod_name.to_owned(),
            ..RunConfig::default()
        };
        for (mod_name, want_gen, want_dist) in [
            ("IsolateInit", 4u64, 4u64),
            ("InitTraceBreaksInvAot", 2u64, 2u64),
            ("NextTraceBreaksAot", 3u64, 3u64),
        ] {
            let spec =
                Arc::new(eistla_sema::load_module_graph(&spec_dir, mod_name, &[]).expect("load"));
            let cfg_text = fs::read_to_string(spec_dir.join(format!("{mod_name}.cfg"))).unwrap();
            let cfg = eistla_syntax::parse_cfg(&cfg_text).expect("cfg");
            let ctx = RuntimeContext::new(Arc::clone(&spec), cfg, [], 1).expect("ctx");
            let eval = HirEvaluator::new(spec);
            let out = run_bfs(&eval, &ctx, &make_bfs_cfg(mod_name));
            assert!(
                matches!(
                    out,
                    CheckOutcome::Success(ref st)
                        if st.states_generated == want_gen && st.distinct_states == want_dist
                ),
                "HIR BFS {mod_name} expected ({want_gen}, {want_dist}), got {out:?}"
            );
        }

        let viol_spec = Arc::new(
            eistla_sema::load_module_graph(&spec_dir, "InitTraceViol", &[]).expect("load"),
        );
        let viol_cfg = eistla_syntax::parse_cfg(
            &fs::read_to_string(spec_dir.join("InitTraceViol.cfg")).unwrap(),
        )
        .expect("cfg");
        let viol_ctx =
            RuntimeContext::new(Arc::clone(&viol_spec), viol_cfg, [], 1).expect("viol_ctx");
        let viol_out = run_bfs(
            &HirEvaluator::new(viol_spec),
            &viol_ctx,
            &make_bfs_cfg("InitTraceViol"),
        );
        assert!(
            matches!(
                viol_out,
                CheckOutcome::Violated(Violation::Invariant { ref trace, .. }, _)
                    if trace.len() == 2
                        && trace[0].action_label == "Initial predicate"
                        && trace[1].action_label.starts_with("Next")
            ),
            "HIR BFS InitTraceViol expected 2-state trace starting at Initial predicate, got {viol_out:?}"
        );
    }

    #[cfg(not(eistla_bazel))]
    #[test]
    #[allow(clippy::too_many_lines)]
    fn m3_1_iter2_all_6_challenger_reproducers_hir_and_aot() {
        use std::fs;

        let manifest_dir = PathBuf::from(env!("CARGO_MANIFEST_DIR"));
        let root = manifest_dir
            .ancestors()
            .nth(2)
            .expect("workspace root")
            .to_path_buf();

        let tmp_guard = super::TempDirGuard::create("eistla_m3_1_iter2").expect("temp dir");
        let tmp_cache = tmp_guard.path().join("cache");
        let spec_dir = tmp_guard.path().join("specs");
        fs::create_dir_all(&spec_dir).unwrap();

        // Bug 1 & Bug 4: 3-level nested INSTANCE WITH + ENABLED + WF_vars + ENABLED (A \cdot B)
        fs::write(
            spec_dir.join("Inner.tla"),
            "\
---- MODULE Inner ----
EXTENDS Naturals
VARIABLES a, b
Init == a = 0 /\\ b = 0
Step == a < 2 /\\ a' = a + 1 /\\ UNCHANGED b
Next == Step \\/ UNCHANGED <<a, b>>
Spec == Init /\\ [][Next]_<<a, b>> /\\ WF_<<a, b>>(Step)
EnStep == ENABLED Step
EnCdot == ENABLED ((a' = a + 1 /\\ UNCHANGED b) \\cdot (a' = a + 10 /\\ UNCHANGED b))
====
",
        )
        .unwrap();
        fs::write(
            spec_dir.join("Mid.tla"),
            "\
---- MODULE Mid ----
EXTENDS Naturals
VARIABLES p, q
I == INSTANCE Inner WITH a <- p, b <- q
MidInit == I!Init
MidNext == I!Next
MidEn == I!EnStep
MidCdot == I!EnCdot
MidSpec == I!Spec
====
",
        )
        .unwrap();
        fs::write(
            spec_dir.join("Outer.tla"),
            "\
---- MODULE Outer ----
EXTENDS Naturals
VARIABLES x, y, z
M == INSTANCE Mid WITH p <- x + y, q <- z
Init == x = 0 /\\ y = 0 /\\ z = 0
InitCdot == x = 0 /\\ y = 0 /\\ z = 5
Next == (x + y < 2 /\\ x' = x + 1 /\\ UNCHANGED <<y, z>>) \\/ UNCHANGED <<x, y, z>>
Spec == Init /\\ [][Next]_<<x, y, z>> /\\ WF_<<x, y, z>>(Next)
SpecCdot == InitCdot /\\ [][Next]_<<x, y, z>>
InvEn == (x + y < 2) <=> M!MidEn
InvCdot == M!MidCdot
RefProp == M!MidSpec
====
",
        )
        .unwrap();
        fs::write(
            spec_dir.join("OuterEn.cfg"),
            "SPECIFICATION Spec\nINVARIANT InvEn\nPROPERTY RefProp\n",
        )
        .unwrap();
        fs::write(
            spec_dir.join("OuterCdot.cfg"),
            "SPECIFICATION SpecCdot\nINVARIANT InvCdot\n",
        )
        .unwrap();

        // Bug 2: \cdot RHS containing UNCHANGED in expression evaluation (ActionProperty + unused op)
        fs::write(
            spec_dir.join("CdotPropRhsUnch.tla"),
            "\
---- MODULE CdotPropRhsUnch ----
EXTENDS Naturals
VARIABLES x, y
Init == x = 0 /\\ y = 0
Next == (x = 0 /\\ x' = 2 /\\ UNCHANGED y) \\/ (x = 2 /\\ UNCHANGED <<x, y>>)
Prop == [][ (x' = 1 /\\ UNCHANGED y) \\cdot (x' = 2 /\\ UNCHANGED y) ]_<<x, y>>
UnusedBad == (x' = 1 /\\ UNCHANGED y) \\cdot (x' = 2 /\\ UNCHANGED y)
====
",
        )
        .unwrap();
        fs::write(
            spec_dir.join("CdotPropRhsUnch.cfg"),
            "INIT Init\nNEXT Next\nPROPERTY Prop\n",
        )
        .unwrap();

        // Bug 3: Compiled ActionSolver UnboundVar deferral (conjuncts + UNCHANGED tuple)
        fs::write(
            spec_dir.join("DeferSimple.tla"),
            "\
---- MODULE DeferSimple ----
EXTENDS Naturals
VARIABLES x, y
Init == x = 0 /\\ y = 0
Next == x' = y' /\\ y' = 1
InvEn == ENABLED (x' = y' /\\ y' = 1)
====
",
        )
        .unwrap();
        fs::write(
            spec_dir.join("DeferSimple.cfg"),
            "INIT Init\nNEXT Next\nINVARIANT InvEn\n",
        )
        .unwrap();

        fs::write(
            spec_dir.join("DeferConj.tla"),
            "\
---- MODULE DeferConj ----
EXTENDS Naturals
VARIABLES x, y
Init == x = 0 /\\ y = 0
Next == (x' # 0 /\\ x' \\in {0, 1, 2}) /\\ (x' = y' /\\ y' = 1)
InvEn == ENABLED ((x' # 0 /\\ x' \\in {0, 1}) /\\ (x' = y' /\\ y' = 1))
====
",
        )
        .unwrap();
        fs::write(
            spec_dir.join("DeferConj.cfg"),
            "INIT Init\nNEXT Next\nINVARIANT InvEn\n",
        )
        .unwrap();

        fs::write(
            spec_dir.join("DeferUnchangedTuple.tla"),
            "\
---- MODULE DeferUnchangedTuple ----
EXTENDS Naturals
VARIABLES x, y
Init == x = 0 /\\ y = 0
Next == UNCHANGED <<x + 1, x>> /\\ y' = 1
InvEn == ENABLED (UNCHANGED <<x + 1, x>> /\\ y' = 1)
====
",
        )
        .unwrap();
        fs::write(
            spec_dir.join("DeferUnchangedTuple.cfg"),
            "INIT Init\nNEXT Next\nINVARIANT InvEn\n",
        )
        .unwrap();

        // Bug 5 & Bug 6: ALIAS empty record [k \in {} |-> 0] + embedded CONFIG closing on `*) ====`
        fs::write(
            spec_dir.join("SameLineEmptyAlias.tla"),
            "\
---- MODULE SameLineEmptyAlias ----
EXTENDS Naturals
VARIABLE x
Init == x = 0
Next == x < 2 /\\ x' = x + 1
Safe == x < 2
AliasEmpty == [k \\in {} |-> 0]
====
---- CONFIG SameLineEmptyAlias ----
INIT Init
NEXT Next
INVARIANT Safe
ALIAS AliasEmpty
(* multiline
comment *) ====
",
        )
        .unwrap();

        let cases: &[(&str, Option<&str>, i32)] = &[
            ("Outer", Some("OuterEn.cfg"), 0),
            ("Outer", Some("OuterCdot.cfg"), 0),
            ("CdotPropRhsUnch", Some("CdotPropRhsUnch.cfg"), 0),
            ("DeferSimple", Some("DeferSimple.cfg"), 0),
            ("DeferConj", Some("DeferConj.cfg"), 0),
            ("DeferUnchangedTuple", Some("DeferUnchangedTuple.cfg"), 0),
            ("SameLineEmptyAlias", Some("SameLineEmptyAlias.tla"), 12),
        ];

        for &(mod_name, cfg_file, want_rc) in cases {
            let tla_path = spec_dir.join(format!("{mod_name}.tla"));
            let mut hir_args = Vec::new();
            let mut aot_args = vec![
                "--aot".to_owned(),
                "--cache-dir".to_owned(),
                tmp_cache.to_string_lossy().into_owned(),
                "--eistla-root".to_owned(),
                root.to_string_lossy().into_owned(),
            ];
            if let Some(cfg) = cfg_file {
                let cfg_path = spec_dir.join(cfg).to_string_lossy().into_owned();
                hir_args.push("-config".to_owned());
                hir_args.push(cfg_path.clone());
                aot_args.push("-config".to_owned());
                aot_args.push(cfg_path);
            }
            let tla_str = tla_path.to_string_lossy().into_owned();
            hir_args.push(tla_str.clone());
            aot_args.push(tla_str);

            assert_eq!(
                super::run_main(&hir_args),
                want_rc,
                "HIR failed for {mod_name} ({cfg_file:?})"
            );
            assert_eq!(
                super::run_main(&aot_args),
                want_rc,
                "AOT failed for {mod_name} ({cfg_file:?})"
            );
        }
    }

    #[cfg(not(eistla_bazel))]
    #[test]
    #[allow(clippy::too_many_lines)]
    fn m3_1_iter3_multi_branch_conj_deferral_hir_and_aot() {
        use eistla_ir::{CheckOutcome, RunConfig, RunMode};
        use eistla_runtime::{HirEvaluator, RuntimeContext, run_bfs};
        use std::fs;
        use std::process::Command;
        use std::sync::Arc;

        let manifest_dir = PathBuf::from(env!("CARGO_MANIFEST_DIR"));
        let root = manifest_dir
            .ancestors()
            .nth(2)
            .expect("workspace root")
            .to_path_buf();

        let tmp_guard = super::TempDirGuard::create("eistla_m3_1_iter3").expect("temp dir");
        let tmp_cache = tmp_guard.path().join("cache");
        let spec_dir = tmp_guard.path().join("specs");
        fs::create_dir_all(&spec_dir).unwrap();

        // A1_DeferBranchApg: branch 1 (x'=1) completes without deferral; branch 2 (x'=2) hits UnboundVar(z).
        fs::write(
            spec_dir.join("DeferBranchApg.tla"),
            "\
---- MODULE DeferBranchApg ----
EXTENDS Integers
VARIABLES x, y, z
Init == x = 0 /\\ y = 0 /\\ z = 0
Next == (x' \\in {1, 2}) /\\ (IF x' = 1 THEN y' = 1 ELSE y' = z') /\\ (z' = 2)
Inv == z \\in {0, 2} /\\ (x = 2 => y = 2)
====
",
        )
        .unwrap();
        fs::write(
            spec_dir.join("DeferBranchApg.cfg"),
            "INIT Init\nNEXT Next\nINVARIANT Inv\n",
        )
        .unwrap();

        // A1b_DeferOrBranchApg: disjunction inside conjunction where branch 1 completes and branch 2 defers.
        fs::write(
            spec_dir.join("DeferOrBranchApg.tla"),
            "\
---- MODULE DeferOrBranchApg ----
EXTENDS Integers
VARIABLES x, y, z
Init == x = 0 /\\ y = 0 /\\ z = 0
Next == (x' \\in {1, 2}) /\\ ((x' = 1 /\\ y' = 1) \\/ (x' = 2 /\\ y' = z')) /\\ (z' = 2)
Inv == z \\in {0, 2} /\\ (x = 2 => y = 2)
====
",
        )
        .unwrap();
        fs::write(
            spec_dir.join("DeferOrBranchApg.cfg"),
            "INIT Init\nNEXT Next\nINVARIANT Inv\n",
        )
        .unwrap();

        for mod_name in ["DeferBranchApg", "DeferOrBranchApg"] {
            let tla_path = spec_dir.join(format!("{mod_name}.tla"));
            let cfg_path = spec_dir.join(format!("{mod_name}.cfg"));

            // HIR exit code and state counts
            let hir_args = vec![
                "-config".to_owned(),
                cfg_path.to_string_lossy().into_owned(),
                tla_path.to_string_lossy().into_owned(),
            ];
            assert_eq!(super::run_main(&hir_args), 0, "HIR failed for {mod_name}");

            let spec =
                Arc::new(eistla_sema::load_module_graph(&spec_dir, mod_name, &[]).expect("load"));
            let cfg_src = fs::read_to_string(&cfg_path).unwrap();
            let parsed_cfg = eistla_syntax::parse_cfg(&cfg_src).expect("parse cfg");
            let ctx = RuntimeContext::new(Arc::clone(&spec), parsed_cfg, [], 1).expect("ctx");
            let eval = HirEvaluator::new(spec);
            let run_cfg = RunConfig {
                mode: RunMode::Check,
                workers: 1,
                seed: 1,
                fp_index: 1,
                check_deadlock: true,
                tool_mode: false,
                lncheck: "final".to_owned(),
                cluster: None,
                work_dir: spec_dir.clone(),
                config_path: cfg_path.clone(),
                root_module: mod_name.to_owned(),
                ..RunConfig::default()
            };
            let bfs_out = run_bfs(&eval, &ctx, &run_cfg);
            assert!(
                matches!(
                    bfs_out,
                    CheckOutcome::Success(ref st)
                        if st.states_generated == 7 && st.distinct_states == 3
                ),
                "HIR BFS {mod_name} expected (7, 3), got {bfs_out:?}"
            );

            // AOT compiled binary exit code and stdout state counts
            let compiled_bin = super::ensure_aot_binary(
                &spec_dir,
                mod_name,
                &[],
                Some(&tmp_cache),
                Some(&root),
                false,
            )
            .unwrap_or_else(|e| {
                panic!("ensure_aot_binary {mod_name} failed: {}", e.into_message())
            });
            let output = Command::new(&compiled_bin)
                .args([
                    "-config",
                    &cfg_path.to_string_lossy(),
                    &tla_path.to_string_lossy(),
                ])
                .output()
                .expect("run compiled AOT binary");
            let rc = output.status.code().unwrap_or(-1);
            let stdout = String::from_utf8_lossy(&output.stdout);
            let stderr = String::from_utf8_lossy(&output.stderr);
            assert_eq!(
                rc, 0,
                "AOT {mod_name} failed; stdout={stdout}\nstderr={stderr}"
            );
            assert!(
                stdout.contains("7 states generated, 3 distinct states found"),
                "AOT {mod_name} must report 7 states & 3 distinct states, got:\n{stdout}"
            );
        }
    }

    #[cfg(not(eistla_bazel))]
    #[test]
    #[allow(clippy::too_many_lines)]
    fn m3_2_r2_challenger_reproducers_hir_and_aot() {
        use eistla_ir::{CheckOutcome, RunConfig, RunMode};
        use eistla_runtime::{HirEvaluator, RuntimeContext, format_outcome_and_exit_code, run_bfs};
        use eistla_sema::load_module_graph;
        use std::fs;
        use std::process::Command;
        use std::sync::Arc;

        let manifest_dir = PathBuf::from(env!("CARGO_MANIFEST_DIR"));
        let root = manifest_dir
            .ancestors()
            .nth(2)
            .expect("workspace root")
            .to_path_buf();
        let tmp_guard = super::TempDirGuard::create("eistla_m3_2_r2").expect("temp dir");
        let base_dir = tmp_guard.path();
        let aot_cache = base_dir.join("aot_cache");
        fs::create_dir_all(&aot_cache).unwrap();

        let cases: &[(&str, &str, &str, i32, Option<&str>)] = &[
            (
                "Cx1Inv",
                "---- MODULE Cx1Inv ----\nEXTENDS Integers\nVARIABLE x\nInit == x = 0\nNext == x' = 1\nInv == (x = 0) \\/ (x = \"a\")\n====\n",
                "INIT Init\nNEXT Next\nINVARIANT Inv\n",
                76,
                None,
            ),
            (
                "Cx1Prop",
                "---- MODULE Cx1Prop ----\nEXTENDS Integers\nVARIABLE x\nInit == x = 0\nNext == x' = 1\nSpec == Init /\\ [][Next]_x\nProp == []((x = 0) \\/ (x = \"a\"))\n====\n",
                "SPECIFICATION Spec\nPROPERTY Prop\n",
                76,
                None,
            ),
            (
                "Cx2CaseTemp",
                "---- MODULE Cx2CaseTemp ----\nEXTENDS Integers\nVARIABLE x\nInit == x = 0\nNext == x' = 0\nSpec == Init /\\ [][Next]_x\nProp == ~(CASE <>(x = 1) -> TRUE [] <>(x = 2) -> TRUE)\n====\n",
                "SPECIFICATION Spec\nPROPERTY Prop\n",
                77,
                Some("CASE expression had no matching arm and no OTHER"),
            ),
            (
                "Cx3WfDiv",
                "---- MODULE Cx3WfDiv ----\nEXTENDS Integers\nVARIABLES x, y\nInit == x = 0 /\\ y = 0\nFlipX == x' = 1 - x /\\ y' = y\nFlipY == x' = x /\\ y' = 1 - y\nNext == FlipX \\/ FlipY\nDivX == ((1 \\div (x' - x)) \\in {-1, 1}) /\\ x' = 1 - x\nSpec == Init /\\ [][Next]_<<x, y>> /\\ WF_x(DivX)\nProp == []<>(x = 1)\n====\n",
                "SPECIFICATION Spec\nPROPERTY Prop\n",
                0,
                None,
            ),
            (
                "Cx4ExistsEmpty",
                "---- MODULE Cx4ExistsEmpty ----\nEXTENDS Integers\nVARIABLE x\nInit == x = 0\nAct(k) == x' = k\nNext == x' = x\nSpec == Init /\\ [][Next]_x /\\ (\\E k \\in {} : WF_x(Act(k)))\nProp == <>(x = 1)\n====\n",
                "SPECIFICATION Spec\nPROPERTY Prop\n",
                77,
                None,
            ),
        ];

        for (mod_name, tla_src, cfg_src, expected_rc, expected_substr) in cases {
            let spec_dir = base_dir.join(mod_name);
            fs::create_dir_all(&spec_dir).unwrap();
            let tla_path = spec_dir.join(format!("{mod_name}.tla"));
            let cfg_path = spec_dir.join(format!("{mod_name}.cfg"));
            fs::write(&tla_path, tla_src).unwrap();
            fs::write(&cfg_path, cfg_src).unwrap();

            let spec = Arc::new(load_module_graph(&spec_dir, mod_name, &[]).expect("load spec"));
            let parsed_cfg = eistla_syntax::parse_cfg(cfg_src).expect("parse cfg");
            let ctx = RuntimeContext::new(Arc::clone(&spec), parsed_cfg, [], 1).expect("ctx");
            let eval = HirEvaluator::new(spec);
            let run_cfg = RunConfig {
                mode: RunMode::Check,
                workers: 1,
                seed: 1,
                fp_index: 1,
                check_deadlock: true,
                tool_mode: false,
                lncheck: "final".to_owned(),
                cluster: None,
                work_dir: spec_dir.clone(),
                config_path: cfg_path.clone(),
                root_module: (*mod_name).to_owned(),
                ..RunConfig::default()
            };
            let out = run_bfs(&eval, &ctx, &run_cfg);
            let (hir_rc, hir_txt) = format_outcome_and_exit_code(&out, &eval, &ctx, &run_cfg);
            assert_eq!(
                hir_rc, *expected_rc,
                "HIR {mod_name} expected {expected_rc}, got {hir_rc}:\n{hir_txt}"
            );
            if let Some(sub) = expected_substr {
                assert!(
                    hir_txt.contains(sub),
                    "HIR {mod_name} missing {sub}:\n{hir_txt}"
                );
            }

            let compiled_bin = super::ensure_aot_binary(
                &spec_dir,
                mod_name,
                &[],
                Some(&aot_cache),
                Some(&root),
                false,
            )
            .unwrap_or_else(|e| {
                panic!("ensure_aot_binary {mod_name} failed: {}", e.into_message())
            });
            let output = Command::new(&compiled_bin)
                .args([
                    "-config",
                    &cfg_path.to_string_lossy(),
                    &tla_path.to_string_lossy(),
                ])
                .output()
                .expect("run compiled AOT binary");
            let aot_rc = output.status.code().unwrap_or(-1);
            let stdout = String::from_utf8_lossy(&output.stdout);
            let stderr = String::from_utf8_lossy(&output.stderr);
            assert_eq!(
                aot_rc, *expected_rc,
                "AOT {mod_name} expected {expected_rc}, got {aot_rc}; stdout={stdout}\nstderr={stderr}"
            );
            if let Some(sub) = expected_substr {
                assert!(
                    stdout.contains(sub) || stderr.contains(sub),
                    "AOT {mod_name} missing {sub}; stdout={stdout}\nstderr={stderr}"
                );
            }
        }

        // Counterexample 5: Higher-order operator & LAMBDA passed through INSTANCE WITH (I!Fair & I!AllInf).
        let ho_dir = base_dir.join("Cx5HoInst");
        fs::create_dir_all(&ho_dir).unwrap();
        let sub_path = ho_dir.join("Cx5Sub.tla");
        let main_path = ho_dir.join("Cx5Main.tla");
        let main_cfg = ho_dir.join("Cx5Main.cfg");
        fs::write(
            &sub_path,
            "---- MODULE Cx5Sub ----\nEXTENDS Integers\nVARIABLE y\nFair(Act(_)) == \\A k \\in {0, 1, 2} : WF_y(Act(k))\nAllInf(Act(_)) == \\A k \\in {0, 1, 2} : []<><<Act(k)>>_y\n====\n",
        )
        .unwrap();
        fs::write(
            &main_path,
            "---- MODULE Cx5Main ----\nEXTENDS Integers\nVARIABLE x\nInit == x = 0\nStep(k) == x' = k\nNext == \\E k \\in {0, 1, 2} : Step(k)\nI == INSTANCE Cx5Sub WITH y <- x\nSpec == Init /\\ [][Next]_x /\\ I!Fair(Step)\nProp == I!AllInf(Step)\nPropLam == I!AllInf(LAMBDA k : x' = k)\n====\n",
        )
        .unwrap();
        let ho_cfg_src = "SPECIFICATION Spec\nPROPERTY Prop\nPROPERTY PropLam\n";
        fs::write(&main_cfg, ho_cfg_src).unwrap();

        let spec = Arc::new(load_module_graph(&ho_dir, "Cx5Main", &[]).expect("load Cx5Main"));
        let parsed_cfg = eistla_syntax::parse_cfg(ho_cfg_src).expect("parse cfg");
        let ctx = RuntimeContext::new(Arc::clone(&spec), parsed_cfg, [], 1).expect("ctx");
        let eval = HirEvaluator::new(spec);
        let run_cfg = RunConfig {
            mode: RunMode::Check,
            workers: 1,
            seed: 1,
            fp_index: 1,
            check_deadlock: true,
            tool_mode: false,
            lncheck: "final".to_owned(),
            cluster: None,
            work_dir: ho_dir.clone(),
            config_path: main_cfg.clone(),
            root_module: "Cx5Main".to_owned(),
            ..RunConfig::default()
        };
        let ho_out = run_bfs(&eval, &ctx, &run_cfg);
        assert!(
            matches!(ho_out, CheckOutcome::Success(_)),
            "HIR Cx5Main expected Success, got {ho_out:?}"
        );

        let compiled_ho = super::ensure_aot_binary(
            &ho_dir,
            "Cx5Main",
            &[],
            Some(&aot_cache),
            Some(&root),
            false,
        )
        .unwrap_or_else(|e| panic!("ensure_aot_binary Cx5Main failed: {}", e.into_message()));
        let ho_aot_out = Command::new(&compiled_ho)
            .args([
                "-config",
                &main_cfg.to_string_lossy(),
                &main_path.to_string_lossy(),
            ])
            .output()
            .expect("run compiled Cx5Main");
        assert_eq!(
            ho_aot_out.status.code().unwrap_or(-1),
            0,
            "AOT Cx5Main failed: stdout={}\nstderr={}",
            String::from_utf8_lossy(&ho_aot_out.stdout),
            String::from_utf8_lossy(&ho_aot_out.stderr)
        );
    }

    #[cfg(not(eistla_bazel))]
    #[test]
    #[allow(clippy::too_many_lines)]
    fn m3_2_r3_challenger_reproducers_hir_and_aot() {
        use eistla_ir::{CheckOutcome, RunConfig, RunMode};
        use eistla_runtime::{HirEvaluator, RuntimeContext, format_outcome_and_exit_code, run_bfs};
        use eistla_sema::load_module_graph;
        use std::fs;
        use std::process::Command;
        use std::sync::Arc;

        let manifest_dir = PathBuf::from(env!("CARGO_MANIFEST_DIR"));
        let root = manifest_dir
            .ancestors()
            .nth(2)
            .expect("workspace root")
            .to_path_buf();
        let tmp_guard = super::TempDirGuard::create("eistla_m3_2_r3").expect("temp dir");
        let base_dir = tmp_guard.path();
        let aot_cache = base_dir.join("_aot_cache");
        fs::create_dir_all(&aot_cache).unwrap();

        let cases: &[(&str, &str, &str, i32, Option<&str>)] = &[
            (
                "AlwaysCaseBogusPass",
                "---- MODULE AlwaysCaseBogusPass ----\nEXTENDS Integers\nVARIABLE x\nInit == x = 0\nNext == (x = 0 /\\ x' = 1) \\/ (x = 1 /\\ x' = 1)\nSpec == Init /\\ [][Next]_x /\\ WF_x(Next)\nProp == [](((x = 1) /\\ (CASE <>(x = 0) -> TRUE)) => (x = 1))\n====\n",
                "SPECIFICATION Spec\nPROPERTY Prop\n",
                77,
                Some("CASE expression had no matching arm and no OTHER"),
            ),
            (
                "AlwaysCaseNoMatch",
                "---- MODULE AlwaysCaseNoMatch ----\nEXTENDS Integers\nVARIABLE x\nInit == x = 0\nNext == (x = 0 /\\ x' = 1) \\/ (x = 1 /\\ x' = 1)\nSpec == Init /\\ [][Next]_x /\\ WF_x(Next)\nProp == [](CASE <>(x = 0) -> TRUE)\n====\n",
                "SPECIFICATION Spec\nPROPERTY Prop\n",
                77,
                Some("CASE expression had no matching arm and no OTHER"),
            ),
            (
                "AlwaysIfCaseNoMatch",
                "---- MODULE AlwaysIfCaseNoMatch ----\nEXTENDS Integers\nVARIABLE x\nInit == x = 0\nNext == (x = 0 /\\ x' = 1) \\/ (x = 1 /\\ x' = 1)\nSpec == Init /\\ [][Next]_x /\\ WF_x(Next)\nProp == [](IF x = 1 THEN (CASE <>(x = 0) -> TRUE) ELSE TRUE)\n====\n",
                "SPECIFICATION Spec\nPROPERTY Prop\n",
                77,
                Some("CASE expression had no matching arm and no OTHER"),
            ),
            (
                "LeadstoCaseNoMatch",
                "---- MODULE LeadstoCaseNoMatch ----\nEXTENDS Integers\nVARIABLE x\nInit == x = 0\nNext == (x = 0 /\\ x' = 1) \\/ (x = 1 /\\ x' = 1)\nSpec == Init /\\ [][Next]_x /\\ WF_x(Next)\nProp == (x = 1) ~> (CASE <>(x = 0) -> TRUE)\n====\n",
                "SPECIFICATION Spec\nPROPERTY Prop\n",
                77,
                Some("CASE expression had no matching arm and no OTHER"),
            ),
            (
                "IfFalseAlwaysCase",
                "---- MODULE IfFalseAlwaysCase ----\nEXTENDS Integers\nVARIABLE x\nInit == x = 0\nNext == (x = 0 /\\ x' = 1) \\/ (x = 1 /\\ x' = 1)\nSpec == Init /\\ [][Next]_x /\\ WF_x(Next)\nProp == IF x = 2 THEN [](CASE <>(x = 0) -> TRUE) ELSE TRUE\n====\n",
                "SPECIFICATION Spec\nPROPERTY Prop\n",
                0,
                None,
            ),
            (
                "SetFilterLetRange2M",
                "---- MODULE SetFilterLetRange2M ----\nEXTENDS Integers\nVARIABLE x\nInit == x = 1\nNext == x' = x\nInv == (LET S == 1..2000000 IN LET H(z) == z = x IN {k \\in S : H(k)}) = {}\n====\n",
                "INIT Init\nNEXT Next\nINVARIANT Inv\n",
                12,
                Some("Invariant Inv is violated"),
            ),
            (
                "SetFilter2MHoLambdaPass",
                "---- MODULE SetFilter2MHoLambdaPass ----\nEXTENDS Integers\nVARIABLE x\nInit == x = 1\nNext == x' = x\nOp(F(_), y) == {k \\in 1..2000000 : F(k) /\\ k = y} = {1}\nInv == Op(LAMBDA z : z = 1, x)\n====\n",
                "INIT Init\nNEXT Next\nINVARIANT Inv\n",
                0,
                None,
            ),
            (
                "SetFilter2MHoLambdaViol",
                "---- MODULE SetFilter2MHoLambdaViol ----\nEXTENDS Integers\nVARIABLE x\nInit == x = 1\nNext == x' = x\nOp(F(_), y) == {k \\in 1..2000000 : F(k) /\\ k = y} = {2}\nInv == Op(LAMBDA z : z = 1, x)\n====\n",
                "INIT Init\nNEXT Next\nINVARIANT Inv\n",
                12,
                Some("Invariant Inv is violated"),
            ),
            (
                "SetFilter2MLetOpEq",
                "---- MODULE SetFilter2MLetOpEq ----\nEXTENDS Integers\nVARIABLE x\nInit == x = 1\nNext == x' = x\nInv == (LET H(z) == z = x IN {k \\in 1..2000000 : H(k)}) = {1}\n====\n",
                "INIT Init\nNEXT Next\nINVARIANT Inv\n",
                0,
                None,
            ),
            (
                "CaseNestedSecondArmShadow",
                "---- MODULE CaseNestedSecondArmShadow ----\nEXTENDS Integers\nVARIABLE x\nInit == x = 0\nNext == x' = 0\nSpec == Init /\\ [][Next]_x\nProp == CASE <>(x = 0) -> TRUE [] <>(x = 0) -> (CASE <>(x = 1) -> TRUE)\n====\n",
                "SPECIFICATION Spec\nPROPERTY Prop\n",
                0,
                None,
            ),
            (
                "InvMultiTypeErrThenNext",
                "---- MODULE InvMultiTypeErrThenNext ----\nEXTENDS Integers\nVARIABLE x\nInit == x = 0\nNext == x' = 1 \\/ (x' = (\"a\" + 1))\nInv == IF x = 1 THEN (x = \"a\") ELSE TRUE\n====\n",
                "INIT Init\nNEXT Next\nINVARIANT Inv\n",
                75,
                None,
            ),
            (
                "SpecFalseConjunct",
                "---- MODULE SpecFalseConjunct ----\nEXTENDS Integers\nVARIABLE x\nInit == x = 0\nNext == x' = x\nSpec == Init /\\ [][Next]_x /\\ FALSE\nProp == <>(x = 1)\n====\n",
                "SPECIFICATION Spec\nPROPERTY Prop\n",
                151,
                Some("The spec is trivially false because FALSE is false."),
            ),
            (
                "SpecFalseNoProp",
                "---- MODULE SpecFalseNoProp ----\nEXTENDS Integers\nVARIABLE x\nInit == x = 0\nNext == x' = x\nSpec == Init /\\ [][Next]_x /\\ FALSE\n====\n",
                "SPECIFICATION Spec\n",
                151,
                Some("The spec is trivially false because FALSE is false."),
            ),
        ];

        for (mod_name, tla_src, cfg_src, expected_rc, expected_substr) in cases {
            let spec_dir = base_dir.join(mod_name);
            fs::create_dir_all(&spec_dir).unwrap();
            let tla_path = spec_dir.join(format!("{mod_name}.tla"));
            let cfg_path = spec_dir.join(format!("{mod_name}.cfg"));
            fs::write(&tla_path, tla_src).unwrap();
            fs::write(&cfg_path, cfg_src).unwrap();

            let spec = Arc::new(load_module_graph(&spec_dir, mod_name, &[]).expect("load spec"));
            let parsed_cfg = eistla_syntax::parse_cfg(cfg_src).expect("parse cfg");
            let ctx = RuntimeContext::new(Arc::clone(&spec), parsed_cfg, [], 1).expect("ctx");
            let eval = HirEvaluator::new(spec);
            let run_cfg = RunConfig {
                mode: RunMode::Check,
                workers: 1,
                seed: 1,
                fp_index: 1,
                check_deadlock: true,
                tool_mode: false,
                lncheck: "final".to_owned(),
                cluster: None,
                work_dir: spec_dir.clone(),
                config_path: cfg_path.clone(),
                root_module: (*mod_name).to_owned(),
                ..RunConfig::default()
            };
            let out = run_bfs(&eval, &ctx, &run_cfg);
            let (hir_rc, hir_txt) = format_outcome_and_exit_code(&out, &eval, &ctx, &run_cfg);
            assert_eq!(
                hir_rc, *expected_rc,
                "HIR {mod_name} expected {expected_rc}, got {hir_rc}:\n{hir_txt}"
            );
            if let Some(sub) = expected_substr {
                assert!(
                    hir_txt.contains(sub),
                    "HIR {mod_name} missing {sub}:\n{hir_txt}"
                );
            }

            let compiled_bin = super::ensure_aot_binary(
                &spec_dir,
                mod_name,
                &[],
                Some(&aot_cache),
                Some(&root),
                false,
            )
            .unwrap_or_else(|e| {
                panic!("ensure_aot_binary {mod_name} failed: {}", e.into_message())
            });
            let output = Command::new(&compiled_bin)
                .args([
                    "-config",
                    &cfg_path.to_string_lossy(),
                    &tla_path.to_string_lossy(),
                ])
                .output()
                .expect("run compiled AOT binary");
            let aot_rc = output.status.code().unwrap_or(-1);
            let stdout = String::from_utf8_lossy(&output.stdout);
            let stderr = String::from_utf8_lossy(&output.stderr);
            assert_eq!(
                aot_rc, *expected_rc,
                "AOT {mod_name} expected {expected_rc}, got {aot_rc}; stdout={stdout}\nstderr={stderr}"
            );
            if let Some(sub) = expected_substr {
                assert!(
                    stdout.contains(sub) || stderr.contains(sub),
                    "AOT {mod_name} missing {sub}; stdout={stdout}\nstderr={stderr}"
                );
            }
        }

        // Counterexample 4: Mixed EnabledVar / SpecVar in INSTANCE fairness.
        let mixed_dir = base_dir.join("Cx4MixedEnabled");
        fs::create_dir_all(&mixed_dir).unwrap();
        let sub_path = mixed_dir.join("Cx4Sub.tla");
        let main_path = mixed_dir.join("Cx4Main.tla");
        let main_cfg = mixed_dir.join("Cx4Main.cfg");
        fs::write(
            &sub_path,
            "---- MODULE Cx4Sub ----\nEXTENDS Integers\nVARIABLES y, w\nFairMixed(Act(_)) == \\A k \\in {0, 1} : WF_<<y, w>>(Act(k) /\\ w' = 1 - w)\n====\n",
        )
        .unwrap();
        fs::write(
            &main_path,
            "---- MODULE Cx4Main ----\nEXTENDS Integers\nVARIABLES x, w\nInit == x = 0 /\\ w = 0\nStep(k) == x' = k\nNext == (\\E k \\in {0, 1} : Step(k)) /\\ w' = 1 - w\nI == INSTANCE Cx4Sub WITH y <- x, w <- w\nSpec == Init /\\ [][Next]_<<x, w>> /\\ I!FairMixed(Step)\nProp == []<>(x = 1)\n====\n",
        )
        .unwrap();
        let mixed_cfg_src = "SPECIFICATION Spec\nPROPERTY Prop\n";
        fs::write(&main_cfg, mixed_cfg_src).unwrap();

        let spec = Arc::new(load_module_graph(&mixed_dir, "Cx4Main", &[]).expect("load Cx4Main"));
        let parsed_cfg = eistla_syntax::parse_cfg(mixed_cfg_src).expect("parse cfg");
        let ctx = RuntimeContext::new(Arc::clone(&spec), parsed_cfg, [], 1).expect("ctx");
        let eval = HirEvaluator::new(spec);
        let run_cfg = RunConfig {
            mode: RunMode::Check,
            workers: 1,
            seed: 1,
            fp_index: 1,
            check_deadlock: true,
            tool_mode: false,
            lncheck: "final".to_owned(),
            cluster: None,
            work_dir: mixed_dir.clone(),
            config_path: main_cfg.clone(),
            root_module: "Cx4Main".to_owned(),
            ..RunConfig::default()
        };
        let mixed_out = run_bfs(&eval, &ctx, &run_cfg);
        assert!(
            matches!(mixed_out, CheckOutcome::Success(_)),
            "HIR Cx4Main expected Success, got {mixed_out:?}"
        );
        let compiled_mixed = super::ensure_aot_binary(
            &mixed_dir,
            "Cx4Main",
            &[],
            Some(&aot_cache),
            Some(&root),
            false,
        )
        .unwrap_or_else(|e| panic!("ensure_aot_binary Cx4Main failed: {}", e.into_message()));
        let mixed_aot_out = Command::new(&compiled_mixed)
            .args([
                "-config",
                &main_cfg.to_string_lossy(),
                &main_path.to_string_lossy(),
            ])
            .output()
            .expect("run compiled Cx4Main");
        assert_eq!(
            mixed_aot_out.status.code().unwrap_or(-1),
            0,
            "AOT Cx4Main failed: stdout={}\nstderr={}",
            String::from_utf8_lossy(&mixed_aot_out.stdout),
            String::from_utf8_lossy(&mixed_aot_out.stderr)
        );
    }

    #[cfg(not(eistla_bazel))]
    #[test]
    #[allow(clippy::too_many_lines)]
    fn m3_2_r4_reviewer_and_challenger_reproducers_hir_and_aot() {
        std::thread::Builder::new()
            .name("m3_2_r4_aot_test".to_owned())
            .stack_size(8 * 1024 * 1024)
            .spawn(m3_2_r4_reviewer_and_challenger_reproducers_hir_and_aot_impl)
            .expect("spawn 8MB stack thread")
            .join()
            .expect("m3_2_r4_aot_test panicked");
    }

    #[cfg(not(eistla_bazel))]
    #[allow(clippy::too_many_lines)]
    fn m3_2_r4_reviewer_and_challenger_reproducers_hir_and_aot_impl() {
        use eistla_ir::{CheckOutcome, RunConfig, RunMode};
        use eistla_runtime::{HirEvaluator, RuntimeContext, format_outcome_and_exit_code, run_bfs};
        use eistla_sema::load_module_graph;
        use std::fmt::Write as _;
        use std::fs;
        use std::process::Command;
        use std::sync::Arc;

        let manifest_dir = PathBuf::from(env!("CARGO_MANIFEST_DIR"));
        let root = manifest_dir
            .ancestors()
            .nth(2)
            .expect("workspace root")
            .to_path_buf();
        let tmp_guard = super::TempDirGuard::create("eistla_m3_2_r4").expect("temp dir");
        let base_dir = tmp_guard.path();
        let aot_cache = base_dir.join("_aot_cache");
        fs::create_dir_all(&aot_cache).unwrap();

        let mut cases: Vec<(String, String, String, i32, Option<&str>)> = Vec::new();

        // 1. Reviewer 3 Critical: >128 variables (130 vars) AOT compilation + execution.
        let mut var_decls = String::from("VARIABLES v0");
        let mut init_conj = String::from("Init ==\n  /\\ v0 = 0");
        let mut next_conj = String::from("Next ==\n  /\\ v0' = v0");
        let mut inv_conj = String::from("Inv ==\n  /\\ v0 = 0");
        for i in 1..130 {
            let _ = write!(var_decls, ", v{i}");
            let _ = write!(init_conj, "\n  /\\ v{i} = 0");
            let _ = write!(next_conj, "\n  /\\ v{i}' = v{i}");
            let _ = write!(inv_conj, "\n  /\\ v{i} = 0");
        }
        let over128_tla = format!(
            "---- MODULE Over128Vars ----\nEXTENDS Integers\n{var_decls}\n{init_conj}\n{next_conj}\n{inv_conj}\n====\n"
        );
        cases.push((
            "Over128Vars".to_owned(),
            over128_tla,
            "INIT Init\nNEXT Next\nINVARIANT Inv\n".to_owned(),
            0,
            None,
        ));

        // 2. Challenger 3 Counterexample 1: AOT SetFilter >1M sibling LET ops + recursive/DynOpSetFilter.
        for (name, tla, cfg, rc, sub) in [
            (
                "AdvSetFilter2MSiblingLetOps",
                "---- MODULE AdvSetFilter2MSiblingLetOps ----\nEXTENDS Integers\nVARIABLE x\nInit == x = 1\nNext == x' = x\nInv == (LET A(z) == z = x\n            B(z) == A(z)\n        IN {k \\in 1..2000000 : B(k)}) = {1}\n====\n",
                "INIT Init\nNEXT Next\nINVARIANT Inv\n",
                0,
                None,
            ),
            (
                "AdvSetFilterHoLetWithSiblingOp",
                "---- MODULE AdvSetFilterHoLetWithSiblingOp ----\nEXTENDS Integers\nVARIABLE x\nInit == x = 1\nNext == x' = x\nInv == (LET G(u) == u = x\n            Apply(F(_), z) == F(z)\n        IN {k \\in 1..2000000 : Apply(G, k)}) = {1}\n====\n",
                "INIT Init\nNEXT Next\nINVARIANT Inv\n",
                0,
                None,
            ),
            (
                "AdvSetFilter2MLetSSiblingOps",
                "---- MODULE AdvSetFilter2MLetSSiblingOps ----\nEXTENDS Integers\nVARIABLE x\nInit == x = 1\nNext == x' = x\nInv == (LET S == 1..2000000 IN LET A(z) == z = x\n                                   B(z) == A(z)\n                               IN {k \\in S : B(k)}) = {1}\n====\n",
                "INIT Init\nNEXT Next\nINVARIANT Inv\n",
                0,
                None,
            ),
            (
                "AdvSetFilterRecLetValidRange2M",
                "---- MODULE AdvSetFilterRecLetValidRange2M ----\nEXTENDS Integers\nVARIABLE x\nInit == x = 1\nNext == x' = x\nInv == (LET RECURSIVE R(_)\n            R(n) == IF n <= 0 THEN TRUE ELSE R(n - 1)\n        IN {k \\in 1..2000000 : R(k)}) = {1}\n====\n",
                "INIT Init\nNEXT Next\nINVARIANT Inv\n",
                75,
                None,
            ),
            (
                "AdvSetFilterMutRec2M",
                "---- MODULE AdvSetFilterMutRec2M ----\nEXTENDS Integers\nVARIABLE x\nInit == x = 1\nNext == x' = x\nInv == (LET RECURSIVE A(_), B(_)\n            A(n) == IF n <= 0 THEN FALSE ELSE B(n - 1)\n            B(n) == IF n <= 0 THEN TRUE ELSE A(n - 1)\n        IN {k \\in 1..2000000 : A(k)}) = {1}\n====\n",
                "INIT Init\nNEXT Next\nINVARIANT Inv\n",
                75,
                None,
            ),
            (
                "DynOpSetFilter",
                "---- MODULE DynOpSetFilter ----\nEXTENDS Integers\nVARIABLE x\nInit == x = 1\nNext == x' = x\nApply(F(_), y) == F(y)\nMakeFilter(y) == LET RECURSIVE Rec(_)\n                     Rec(n) == IF n <= 0 THEN 1 ELSE Rec(n - 1)\n                 IN {k \\in 1..2000000 : k = Rec(y)}\nInv == 1 \\in Apply(MakeFilter, x)\n====\n",
                "INIT Init\nNEXT Next\nINVARIANT Inv\n",
                0,
                None,
            ),
            // 3. Challenger 3 Counterexample 2: constant-false 0-ary Helper conjuncts in SPECIFICATION.
            (
                "AdvSpecHelperTrueAndFalse",
                "---- MODULE AdvSpecHelperTrueAndFalse ----\nEXTENDS Integers\nVARIABLE x\nInit == x = 0\nNext == x' = x\nHelper == TRUE /\\ FALSE\nSpec == Init /\\ [][Next]_x /\\ Helper\n====\n",
                "SPECIFICATION Spec\n",
                151,
                Some("The spec is trivially false because Helper is false."),
            ),
            (
                "TlcCheckSpecHelper1Eq2",
                "---- MODULE TlcCheckSpecHelper1Eq2 ----\nEXTENDS Integers\nVARIABLE x\nInit == x = 0\nNext == x' = x\nHelper == (1 = 2)\nSpec == Init /\\ [][Next]_x /\\ Helper\n====\n",
                "SPECIFICATION Spec\n",
                151,
                Some("The spec is trivially false because Helper is false."),
            ),
            (
                "TlcCheckSpecHelperNotTrue",
                "---- MODULE TlcCheckSpecHelperNotTrue ----\nEXTENDS Integers\nVARIABLE x\nInit == x = 0\nNext == x' = x\nHelper == ~TRUE\nSpec == Init /\\ [][Next]_x /\\ Helper\n====\n",
                "SPECIFICATION Spec\n",
                151,
                Some("The spec is trivially false because Helper is false."),
            ),
            (
                "SpecInline1Eq2",
                "---- MODULE SpecInline1Eq2 ----\nEXTENDS Integers\nVARIABLE x\nInit == x = 0\nNext == x' = x\nSpec == Init /\\ [][Next]_x /\\ (1 = 2)\n====\n",
                "SPECIFICATION Spec\n",
                0,
                None,
            ),
            // 4. Challenger 3 Counterexample 3: temporal CASE with all_state_guards in dead/shadowed branches.
            (
                "AdvCaseStateGuardsShadowed",
                "---- MODULE AdvCaseStateGuardsShadowed ----\nEXTENDS Integers\nVARIABLE x\nInit == x = 0\nNext == x' = 0\nSpec == Init /\\ [][Next]_x\nProp == CASE <>(x = 0) -> TRUE [] <>(x = 0) -> (CASE x = 1 -> <>(x = 1))\n====\n",
                "SPECIFICATION Spec\nPROPERTY Prop\n",
                0,
                None,
            ),
            (
                "AdvCaseStateGuardsTempIfFalse",
                "---- MODULE AdvCaseStateGuardsTempIfFalse ----\nEXTENDS Integers\nVARIABLE x\nInit == x = 0\nNext == (x = 0 /\\ x' = 1) \\/ (x = 1 /\\ x' = 1)\nSpec == Init /\\ [][Next]_x /\\ WF_x(Next)\nProp == IF <>(x = 99) THEN (CASE x = 0 -> <>(x = 1)) ELSE TRUE\n====\n",
                "SPECIFICATION Spec\nPROPERTY Prop\n",
                0,
                None,
            ),
            (
                "CaseStateGuardNoOtherNomatch",
                "---- MODULE CaseStateGuardNoOtherNomatch ----\nEXTENDS Integers\nVARIABLE x\nInit == x = 2\nNext == x' = 2\nSpec == Init /\\ [][Next]_x\nProp == CASE x = 0 -> <>(x = 1) [] x = 1 -> <>(x = 0)\n====\n",
                "SPECIFICATION Spec\nPROPERTY Prop\n",
                77,
                Some("CASE expression had no matching arm and no OTHER"),
            ),
        ] {
            cases.push((name.to_owned(), tla.to_owned(), cfg.to_owned(), rc, sub));
        }

        for (mod_name, tla_src, cfg_src, expected_rc, expected_substr) in &cases {
            let spec_dir = base_dir.join(mod_name);
            fs::create_dir_all(&spec_dir).unwrap();
            let tla_path = spec_dir.join(format!("{mod_name}.tla"));
            let cfg_path = spec_dir.join(format!("{mod_name}.cfg"));
            fs::write(&tla_path, tla_src).unwrap();
            fs::write(&cfg_path, cfg_src).unwrap();

            let spec = Arc::new(load_module_graph(&spec_dir, mod_name, &[]).expect("load spec"));
            let parsed_cfg = eistla_syntax::parse_cfg(cfg_src).expect("parse cfg");
            let ctx = RuntimeContext::new(Arc::clone(&spec), parsed_cfg, [], 1).expect("ctx");
            let eval = HirEvaluator::new(spec);
            let run_cfg = RunConfig {
                mode: RunMode::Check,
                workers: 1,
                seed: 1,
                fp_index: 1,
                check_deadlock: true,
                tool_mode: false,
                lncheck: "final".to_owned(),
                cluster: None,
                work_dir: spec_dir.clone(),
                config_path: cfg_path.clone(),
                root_module: mod_name.clone(),
                ..RunConfig::default()
            };
            let out = run_bfs(&eval, &ctx, &run_cfg);
            let (hir_rc, hir_txt) = format_outcome_and_exit_code(&out, &eval, &ctx, &run_cfg);
            assert_eq!(
                hir_rc, *expected_rc,
                "HIR {mod_name} expected {expected_rc}, got {hir_rc}:\n{hir_txt}"
            );
            if let Some(sub) = expected_substr {
                assert!(
                    hir_txt.contains(sub),
                    "HIR {mod_name} missing {sub}:\n{hir_txt}"
                );
            }

            let compiled_bin = super::ensure_aot_binary(
                &spec_dir,
                mod_name,
                &[],
                Some(&aot_cache),
                Some(&root),
                false,
            )
            .unwrap_or_else(|e| {
                panic!("ensure_aot_binary {mod_name} failed: {}", e.into_message())
            });
            let output = Command::new(&compiled_bin)
                .args([
                    "-config",
                    &cfg_path.to_string_lossy(),
                    &tla_path.to_string_lossy(),
                ])
                .output()
                .expect("run compiled AOT binary");
            let aot_rc = output.status.code().unwrap_or(-1);
            let stdout = String::from_utf8_lossy(&output.stdout);
            let stderr = String::from_utf8_lossy(&output.stderr);
            assert_eq!(
                aot_rc, *expected_rc,
                "AOT {mod_name} expected {expected_rc}, got {aot_rc}; stdout={stdout}\nstderr={stderr}"
            );
            if let Some(sub) = expected_substr {
                assert!(
                    stdout.contains(sub) || stderr.contains(sub),
                    "AOT {mod_name} missing {sub}; stdout={stdout}\nstderr={stderr}"
                );
            }
        }

        // 5. >128-var mixed EnabledVar/SpecVar INSTANCE fairness (130 vars).
        let over128_mixed_dir = base_dir.join("Over128Mixed");
        fs::create_dir_all(&over128_mixed_dir).unwrap();
        let mut extra_vars = String::new();
        let mut extra_init = String::new();
        let mut extra_next = String::new();
        for i in 2..130 {
            let _ = write!(extra_vars, ", v{i}");
            let _ = write!(extra_init, "\n  /\\ v{i} = 0");
            let _ = write!(extra_next, "\n  /\\ v{i}' = v{i}");
        }
        let sub_path = over128_mixed_dir.join("Over128Sub.tla");
        let main_path = over128_mixed_dir.join("Over128Main.tla");
        let main_cfg = over128_mixed_dir.join("Over128Main.cfg");
        fs::write(
            &sub_path,
            "---- MODULE Over128Sub ----\nEXTENDS Integers\nVARIABLES y, w\nFairMixed(Act(_)) == \\A k \\in {0, 1} : WF_<<y, w>>(Act(k) /\\ w' = 1 - w)\n====\n",
        )
        .unwrap();
        fs::write(
            &main_path,
            format!(
                "---- MODULE Over128Main ----\nEXTENDS Integers\nVARIABLES x, w{extra_vars}\nInit ==\n  /\\ x = 0\n  /\\ w = 0{extra_init}\nStep(k) == x' = k\nNext ==\n  /\\ (\\E k \\in {{0, 1}} : Step(k))\n  /\\ w' = 1 - w{extra_next}\nI == INSTANCE Over128Sub WITH y <- x, w <- w\nSpec == Init /\\ [][Next]_<<x, w>> /\\ I!FairMixed(Step)\nProp == []<>(x = 1)\n====\n"
            ),
        )
        .unwrap();
        let mixed_cfg_src = "SPECIFICATION Spec\nPROPERTY Prop\n";
        fs::write(&main_cfg, mixed_cfg_src).unwrap();

        let spec =
            Arc::new(load_module_graph(&over128_mixed_dir, "Over128Main", &[]).expect("load"));
        let parsed_cfg = eistla_syntax::parse_cfg(mixed_cfg_src).expect("parse cfg");
        let ctx = RuntimeContext::new(Arc::clone(&spec), parsed_cfg, [], 1).expect("ctx");
        let eval = HirEvaluator::new(spec);
        let run_cfg = RunConfig {
            mode: RunMode::Check,
            workers: 1,
            seed: 1,
            fp_index: 1,
            check_deadlock: true,
            tool_mode: false,
            lncheck: "final".to_owned(),
            cluster: None,
            work_dir: over128_mixed_dir.clone(),
            config_path: main_cfg.clone(),
            root_module: "Over128Main".to_owned(),
            ..RunConfig::default()
        };
        let mixed_out = run_bfs(&eval, &ctx, &run_cfg);
        assert!(
            matches!(mixed_out, CheckOutcome::Success(_)),
            "HIR Over128Main expected Success, got {mixed_out:?}"
        );
        let compiled_mixed = super::ensure_aot_binary(
            &over128_mixed_dir,
            "Over128Main",
            &[],
            Some(&aot_cache),
            Some(&root),
            false,
        )
        .unwrap_or_else(|e| panic!("ensure_aot_binary Over128Main failed: {}", e.into_message()));
        let mixed_aot_out = Command::new(&compiled_mixed)
            .args([
                "-config",
                &main_cfg.to_string_lossy(),
                &main_path.to_string_lossy(),
            ])
            .output()
            .expect("run compiled Over128Main");
        assert_eq!(
            mixed_aot_out.status.code().unwrap_or(-1),
            0,
            "AOT Over128Main failed: stdout={}\nstderr={}",
            String::from_utf8_lossy(&mixed_aot_out.stdout),
            String::from_utf8_lossy(&mixed_aot_out.stderr)
        );

        // 6. INSTANCE I!Helper where Helper == (1 = 2) -> exit 151 ("I!Helper is false.")
        let inst_dir = base_dir.join("InstHelperConstFalse");
        fs::create_dir_all(&inst_dir).unwrap();
        let inst_sub = inst_dir.join("InstHelperSub.tla");
        let inst_main = inst_dir.join("InstHelperMain.tla");
        let inst_cfg = inst_dir.join("InstHelperMain.cfg");
        fs::write(
            &inst_sub,
            "---- MODULE InstHelperSub ----\nEXTENDS Integers\nHelper == 1 = 2\n====\n",
        )
        .unwrap();
        fs::write(
            &inst_main,
            "---- MODULE InstHelperMain ----\nEXTENDS Integers\nVARIABLE x\nI == INSTANCE InstHelperSub\nInit == x = 0\nNext == x' = x\nSpec == Init /\\ [][Next]_x /\\ I!Helper\n====\n",
        )
        .unwrap();
        let inst_cfg_src = "SPECIFICATION Spec\n";
        fs::write(&inst_cfg, inst_cfg_src).unwrap();
        let inst_spec = Arc::new(
            load_module_graph(&inst_dir, "InstHelperMain", &[]).expect("load InstHelperMain"),
        );
        let inst_parsed_cfg = eistla_syntax::parse_cfg(inst_cfg_src).expect("parse cfg");
        let inst_ctx =
            RuntimeContext::new(Arc::clone(&inst_spec), inst_parsed_cfg, [], 1).expect("ctx");
        let inst_eval = HirEvaluator::new(inst_spec);
        let inst_run_cfg = RunConfig {
            mode: RunMode::Check,
            workers: 1,
            seed: 1,
            fp_index: 1,
            check_deadlock: true,
            tool_mode: false,
            lncheck: "final".to_owned(),
            cluster: None,
            work_dir: inst_dir.clone(),
            config_path: inst_cfg.clone(),
            root_module: "InstHelperMain".to_owned(),
            ..RunConfig::default()
        };
        let (inst_hir_rc, inst_hir_txt) = format_outcome_and_exit_code(
            &run_bfs(&inst_eval, &inst_ctx, &inst_run_cfg),
            &inst_eval,
            &inst_ctx,
            &inst_run_cfg,
        );
        assert_eq!(inst_hir_rc, 151, "HIR InstHelperMain:\n{inst_hir_txt}");
        assert!(
            inst_hir_txt.contains("The spec is trivially false because I!Helper is false."),
            "HIR InstHelperMain msg:\n{inst_hir_txt}"
        );
        let compiled_inst = super::ensure_aot_binary(
            &inst_dir,
            "InstHelperMain",
            &[],
            Some(&aot_cache),
            Some(&root),
            false,
        )
        .unwrap_or_else(|e| {
            panic!(
                "ensure_aot_binary InstHelperMain failed: {}",
                e.into_message()
            )
        });
        let inst_aot_out = Command::new(&compiled_inst)
            .args([
                "-config",
                &inst_cfg.to_string_lossy(),
                &inst_main.to_string_lossy(),
            ])
            .output()
            .expect("run InstHelperMain");
        assert_eq!(inst_aot_out.status.code().unwrap_or(-1), 151);
        let inst_aot_txt = format!(
            "{}{}",
            String::from_utf8_lossy(&inst_aot_out.stdout),
            String::from_utf8_lossy(&inst_aot_out.stderr)
        );
        assert!(
            inst_aot_txt.contains("The spec is trivially false because I!Helper is false."),
            "AOT InstHelperMain msg:\n{inst_aot_txt}"
        );

        // 7. Dynamic eval_hir_dyn sibling LET SetFilter >1M (0) & mutually-recursive AOT 1 \in (75).
        let dyn_dir = base_dir.join("DynSiblingLetSf");
        fs::create_dir_all(&dyn_dir).unwrap();
        let dyn_tla = dyn_dir.join("DynSiblingLetSf.tla");
        let dyn_cfg = dyn_dir.join("DynSiblingLetSf.cfg");
        fs::write(
            &dyn_tla,
            "---- MODULE DynSiblingLetSf ----\nEXTENDS Integers\nVARIABLE x\nInit == x = 1\nNext == x' = x\nApply(F(_), y) == F(y)\nMakeFilter(y) == LET A(z) == z = y\n                     B(z) == A(z)\n                 IN {k \\in 1..2000000 : B(k)}\nInv == 1 \\in Apply(MakeFilter, x)\n====\n",
        )
        .unwrap();
        let dyn_cfg_src = "INIT Init\nNEXT Next\nINVARIANT Inv\n";
        fs::write(&dyn_cfg, dyn_cfg_src).unwrap();
        let compiled_dyn = super::ensure_aot_binary(
            &dyn_dir,
            "DynSiblingLetSf",
            &[],
            Some(&aot_cache),
            Some(&root),
            false,
        )
        .unwrap_or_else(|e| {
            panic!(
                "ensure_aot_binary DynSiblingLetSf failed: {}",
                e.into_message()
            )
        });
        let dyn_aot_out = Command::new(&compiled_dyn)
            .args([
                "-config",
                &dyn_cfg.to_string_lossy(),
                &dyn_tla.to_string_lossy(),
            ])
            .output()
            .expect("run DynSiblingLetSf");
        assert_eq!(
            dyn_aot_out.status.code().unwrap_or(-1),
            0,
            "AOT DynSiblingLetSf failed: stdout={}\nstderr={}",
            String::from_utf8_lossy(&dyn_aot_out.stdout),
            String::from_utf8_lossy(&dyn_aot_out.stderr)
        );
    }

    #[test]
    fn m3_3_wrapper_flag_stripping_and_help_detection() {
        let with_help = args(&["--aot", "-help", "Spec.tla"]);
        assert_eq!(parse_cli_mode(&with_help).unwrap(), CliMode::Help);

        let user_file_dash_h = args(&[
            "--aot",
            "-userFile",
            "-h",
            "-dump",
            "dot,actionlabels",
            "out.dot",
            "-generateSpecTE",
            "nomonolith",
            "Spec.tla",
        ]);
        match parse_cli_mode(&user_file_dash_h).unwrap() {
            CliMode::Check { wrapper, tlc_args } => {
                assert!(wrapper.aot);
                assert_eq!(
                    tlc_args,
                    args(&[
                        "-userFile",
                        "-h",
                        "-dump",
                        "dot,actionlabels",
                        "out.dot",
                        "-generateSpecTE",
                        "nomonolith",
                        "Spec.tla",
                    ])
                );
            }
            other => panic!("expected CliMode::Check, got {other:?}"),
        }
    }

    #[cfg(not(eistla_bazel))]
    #[test]
    #[allow(clippy::too_many_lines)]
    fn m3_3_iter2_challenger_remediations_hir_and_aot() {
        use std::fs;
        use std::process::Command;
        use std::sync::Arc;

        let manifest_dir = PathBuf::from(env!("CARGO_MANIFEST_DIR"));
        let root = manifest_dir
            .ancestors()
            .nth(2)
            .expect("workspace root")
            .to_path_buf();
        let tmp_guard = super::TempDirGuard::create("eistla_aot_m33_r2").expect("temp dir");
        let aot_cache = tmp_guard.path().join("cache");
        let spec_dir = tmp_guard.path().join("specs");
        fs::create_dir_all(&spec_dir).unwrap();

        let suite_src = "\
---- MODULE M33AotSuite ----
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
====
";
        let suite_tla = spec_dir.join("M33AotSuite.tla");
        fs::write(&suite_tla, suite_src).unwrap();
        let compiled = super::ensure_aot_binary(
            &spec_dir,
            "M33AotSuite",
            &[],
            Some(&aot_cache),
            Some(&root),
            false,
        )
        .unwrap_or_else(|e| panic!("ensure_aot_binary M33AotSuite failed: {}", e.into_message()));

        let run_both = |cfg_name: &str, cfg_body: &str, extra: &[&str]| -> (i32, String) {
            let cfg_p = spec_dir.join(cfg_name);
            fs::write(&cfg_p, cfg_body).unwrap();
            let mut full_args: Vec<String> = extra.iter().map(|s| (*s).to_owned()).collect();
            full_args.push("-config".to_owned());
            full_args.push(cfg_p.to_string_lossy().into_owned());
            full_args.push(suite_tla.to_string_lossy().into_owned());

            let parsed = eistla_runtime::parse_cli_args(&full_args).expect("parse args");
            let loaded = Arc::new(
                eistla_sema::load_module_graph(&spec_dir, "M33AotSuite", &[]).expect("load"),
            );
            let hir_eval = eistla_runtime::HirEvaluator::new(Arc::clone(&loaded));
            let hir_rc = eistla_cli::run_with_parsed(parsed, &loaded, &hir_eval);

            let aot_out = Command::new(&compiled)
                .args(&full_args)
                .output()
                .expect("run compiled M33AotSuite");
            let aot_rc = aot_out.status.code().unwrap_or(-1);
            let aot_txt = format!(
                "{}{}",
                String::from_utf8_lossy(&aot_out.stdout),
                String::from_utf8_lossy(&aot_out.stderr)
            );
            assert_eq!(
                hir_rc, aot_rc,
                "{cfg_name}: HIR={hir_rc} AOT={aot_rc}\n{aot_txt}"
            );
            (aot_rc, aot_txt)
        };

        for inv in ["InvSetFilterAll", "InvUnion", "InvSubBag"] {
            let (rc, _) = run_both(
                &format!("{inv}.cfg"),
                &format!("INIT Init0\nNEXT NextId\nINVARIANT {inv}\n"),
                &["-maxSetSize", "17", "-deadlock"],
            );
            assert_eq!(rc, 75, "{inv}");
        }
        assert_eq!(
            run_both(
                "max_sf.cfg",
                "INIT InitFilterAll\nNEXT NextId\n",
                &["-maxSetSize", "17", "-deadlock"]
            )
            .0,
            75
        );
        assert_eq!(
            run_both(
                "max_sf_sm.cfg",
                "INIT InitFilterSmall\nNEXT NextId\n",
                &["-maxSetSize", "3", "-deadlock"]
            )
            .0,
            0
        );
        assert_eq!(
            run_both(
                "max_uni.cfg",
                "INIT InitUnion\nNEXT NextId\n",
                &["-maxSetSize", "17", "-deadlock"]
            )
            .0,
            75
        );
        for init_op in [
            "InitSubset",
            "InitFuncSet",
            "InitRecSet",
            "InitCross",
            "InitMapSmall",
            "InitLit20",
        ] {
            assert_eq!(
                run_both(
                    &format!("{init_op}.cfg"),
                    &format!("INIT {init_op}\nNEXT NextId\n"),
                    &["-maxSetSize", "3", "-deadlock"],
                )
                .0,
                0,
                "{init_op}"
            );
        }
        assert_eq!(
            run_both(
                "inv_lit20.cfg",
                "INIT Init0\nNEXT NextId\nINVARIANT InvLit20\n",
                &["-maxSetSize", "17", "-deadlock"]
            )
            .0,
            0
        );

        let (crc, ctxt) = run_both(
            "cont_dead.cfg",
            "INIT InitCont\nNEXT NextCont\nINVARIANT InvCont\n",
            &["-continue"],
        );
        assert_eq!(crc, 11, "{ctxt}");
        assert!(
            !ctxt.contains("Model checking completed. No error has been found."),
            "{ctxt}"
        );

        let (drc, dtxt) = run_both(
            "dfid_cont_dead.cfg",
            "INIT InitCont\nNEXT NextCont\nINVARIANT InvCont\n",
            &["-dfid", "4", "-continue"],
        );
        assert_eq!(drc, 11, "{dtxt}");
        assert!(
            !dtxt.contains("Model checking completed. No error has been found."),
            "{dtxt}"
        );

        assert_eq!(
            run_both("next_unb.cfg", "INIT Init0\nNEXT NextUnbound\n", &[]).0,
            75
        );
        for nop in ["NextUnbound", "NextTypeErr", "NextAssert"] {
            assert_eq!(
                run_both(
                    &format!("sim_{nop}.cfg"),
                    &format!("INIT Init0\nNEXT {nop}\n"),
                    &["-simulate", "num=2", "-depth", "3"],
                )
                .0,
                255
            );
        }

        let terse_aot_log = spec_dir.join("terse_aot.log");
        assert_eq!(
            run_both(
                "terse_on.cfg",
                "INIT InitTerse\nNEXT NextId\n",
                &[
                    "-terse",
                    "-deadlock",
                    "-userFile",
                    &terse_aot_log.to_string_lossy()
                ],
            )
            .0,
            0
        );
        assert_eq!(
            fs::read_to_string(&terse_aot_log).unwrap(),
            "SUBSET 1..3\nSUBSET {1, 2}\n{1, 2, 3, 4}\n"
        );
        assert_eq!(
            run_both(
                "terse_inf.cfg",
                "INIT InitTerseInf\nNEXT NextId\n",
                &["-deadlock"]
            )
            .0,
            75
        );
        assert_eq!(
            run_both(
                "ts_any.cfg",
                "INIT Init0\nNEXT NextId\nINVARIANT InvToStringAny\n",
                &["-deadlock"]
            )
            .0,
            0
        );

        // Finding #7: --aot UserFileViol2 must NOT duplicate PrintT lines during trace replay
        let uf_cfg = spec_dir.join("user_viol.cfg");
        fs::write(&uf_cfg, "INIT InitUser\nNEXT NextUser\nINVARIANT InvUser\n").unwrap();
        let hir_ulog = spec_dir.join("uf_hir.log");
        let aot_ulog = spec_dir.join("uf_aot.log");
        let hir_args = vec![
            "-userFile".to_owned(),
            hir_ulog.to_string_lossy().into_owned(),
            "-workers".to_owned(),
            "2".to_owned(),
            "-config".to_owned(),
            uf_cfg.to_string_lossy().into_owned(),
            suite_tla.to_string_lossy().into_owned(),
        ];
        let parsed_uf = eistla_runtime::parse_cli_args(&hir_args).unwrap();
        let loaded_uf =
            Arc::new(eistla_sema::load_module_graph(&spec_dir, "M33AotSuite", &[]).unwrap());
        let eval_uf = eistla_runtime::HirEvaluator::new(Arc::clone(&loaded_uf));
        assert_eq!(
            eistla_cli::run_with_parsed(parsed_uf, &loaded_uf, &eval_uf),
            12
        );
        let aot_uf_out = Command::new(&compiled)
            .args([
                "-userFile",
                &aot_ulog.to_string_lossy(),
                "-workers",
                "2",
                "-config",
                &uf_cfg.to_string_lossy(),
                &suite_tla.to_string_lossy(),
            ])
            .output()
            .unwrap();
        assert_eq!(aot_uf_out.status.code().unwrap_or(-1), 12);
        let hir_ulog_txt = fs::read_to_string(&hir_ulog).unwrap();
        let aot_ulog_txt = fs::read_to_string(&aot_ulog).unwrap();
        assert_eq!(
            hir_ulog_txt.matches("\"uf_init\"").count(),
            1,
            "HIR duplicated init print: {hir_ulog_txt}"
        );
        assert_eq!(
            aot_ulog_txt.matches("\"uf_init\"").count(),
            1,
            "AOT duplicated init print during replay: {aot_ulog_txt}"
        );
        assert_eq!(
            aot_ulog_txt.matches("<<\"uf_next\", 0>>").count(),
            1,
            "AOT duplicated next print during replay: {aot_ulog_txt}"
        );

        // Finding #8: UserFileViol pre-parse truncation on exit 150
        let bad_tla = spec_dir.join("BadParse.tla");
        fs::write(&bad_tla, "---- MODULE BadParse ----\nBROKEN ===\n").unwrap();
        let stale_log = spec_dir.join("stale_150.log");
        fs::write(&stale_log, "STALE_CONTENT\n").unwrap();
        let rc_150 = super::run_check_mode(
            &super::WrapperFlags::default(),
            &[
                "-userFile".to_owned(),
                stale_log.to_string_lossy().into_owned(),
                bad_tla.to_string_lossy().into_owned(),
            ],
        );
        assert_eq!(rc_150, 150);
        assert_eq!(fs::read_to_string(&stale_log).unwrap(), "");
    }

    #[test]
    fn m4_1_strip_wrapper_module_and_dump_dot_txt() {
        let input = args(&[
            "check",
            "--aot",
            "--module",
            "/deps/A.tla",
            "--module=/deps/B.tla",
            "-dump",
            "dot.txt",
            "Root.tla",
        ]);
        match super::parse_cli_mode(&input).expect("parse ok") {
            super::CliMode::Check { wrapper, tlc_args } => {
                assert!(wrapper.aot);
                assert_eq!(
                    wrapper.modules,
                    vec![PathBuf::from("/deps/A.tla"), PathBuf::from("/deps/B.tla")]
                );
                assert_eq!(tlc_args, args(&["-dump", "dot.txt", "Root.tla"]));
            }
            other => panic!("expected CliMode::Check, got {other:?}"),
        }

        // Empty --module= rejects cleanly with exit code 151.
        let bad = args(&["check", "--module=", "Root.tla"]);
        assert_eq!(super::parse_cli_mode(&bad).unwrap_err().0, 151);

        // Print help includes --module option.
        assert!(super::parse_cli_mode(&args(&["--help"])).is_ok());
    }

    #[cfg(not(eistla_bazel))]
    #[test]
    #[allow(clippy::too_many_lines)]
    fn m4_1_check_aot_module_compound_inf_func_rec_func_and_m33_flags() {
        use std::fs;
        use std::process::Command;

        let manifest_dir = PathBuf::from(env!("CARGO_MANIFEST_DIR"));
        let root = manifest_dir
            .ancestors()
            .nth(2)
            .expect("workspace root")
            .to_path_buf();
        let tmp_guard = super::TempDirGuard::create("eistla_aot_m41").expect("temp dir");
        let aot_cache = tmp_guard.path().join("cache");
        let dep_dir = tmp_guard.path().join("deps");
        let spec_dir = tmp_guard.path().join("specs");
        fs::create_dir_all(&dep_dir).unwrap();
        fs::create_dir_all(&spec_dir).unwrap();

        let helper_tla = dep_dir.join("M41ExtHelper.tla");
        fs::write(
            &helper_tla,
            "\
---- MODULE M41ExtHelper ----
EXTENDS Naturals
AddTen(n) == n + 10
DoubleNat == {n \\in Nat : n % 2 = 0}
====
",
        )
        .unwrap();

        let root_tla = spec_dir.join("M41Root.tla");
        fs::write(
            &root_tla,
            "\
---- MODULE M41Root ----
EXTENDS Naturals, Sequences, TLC, M41ExtHelper
CONSTANT DomC
VARIABLE x

MyNat == Nat
Fact[n \\in Nat] == IF n = 0 THEN 1 ELSE n * Fact[n - 1]
FSub[s \\in SUBSET Nat] == 1
FEven[n \\in DoubleNat] == n + 1
FLargeFilter[n \\in {k \\in 1..2000000 : k < 5}] == n * 2
FDiff[n \\in Nat \\ {0}] == n + 3
FFuncSet[f \\in [{1} -> {2}]] == f[1]
FFuncSetInf[f \\in [Nat -> {2}]] == 1
FIndirDom[n \\in DomC] == n + 1
FDomLazy[k \\in DOMAIN FDiff] == FDiff[k] + 1

ASSUME AddTen(Fact[4]) = 34
ASSUME FSub[{1, 2}] = 1
ASSUME FEven[4] = 5
ASSUME FLargeFilter[3] = 6
ASSUME FDiff[5] = 8
ASSUME FFuncSet[[i \\in {1} |-> 2]] = 2
ASSUME FIndirDom[7] = 8
ASSUME FDomLazy[5] = 9

Init == x = 0
Next == x < 2 /\\ x' = x + 1
Spec == Init /\\ [][Next]_x
Inv == x < 10
InvCont == x < 1
MyView == x
AliasOp == [x |-> x, f4 |-> Fact[4]]
====
",
        )
        .unwrap();

        let cfg_ok = spec_dir.join("M41Ok.cfg");
        fs::write(
            &cfg_ok,
            "SPECIFICATION Spec\nCONSTANT DomC <- Nat\nINVARIANT Inv\nVIEW MyView\nALIAS AliasOp\n",
        )
        .unwrap();

        // 1. eistla check --module ... in BOTH HIR and --aot modes!
        let hir_wrapper = super::WrapperFlags {
            aot: false,
            no_cache: false,
            cache_dir: None,
            eistla_root: None,
            modules: vec![helper_tla.clone()],
            extern_modules: Vec::new(),
        };
        let aot_wrapper = super::WrapperFlags {
            aot: true,
            no_cache: false,
            cache_dir: Some(aot_cache.clone()),
            eistla_root: Some(root.clone()),
            modules: vec![helper_tla],
            extern_modules: Vec::new(),
        };
        let check_args = args(&[
            "-deadlock",
            "-config",
            &cfg_ok.to_string_lossy(),
            &root_tla.to_string_lossy(),
        ]);
        assert_eq!(super::run_check_mode(&hir_wrapper, &check_args), 0);
        assert_eq!(super::run_check_mode(&aot_wrapper, &check_args), 0);

        // 2. Compiled binary directly exercises generated FastSpecEvaluator & GeneratedSpec for M3.3 flags.
        let dump_file = spec_dir.join("dot.txt");
        let coverage_args = args(&[
            "-deadlock",
            "-coverage",
            "1",
            "-dfid",
            "5",
            "-maxSetSize",
            "1000",
            "-terse",
            "-dump",
            &dump_file.to_string_lossy(),
            "-config",
            &cfg_ok.to_string_lossy(),
            &root_tla.to_string_lossy(),
        ]);
        assert_eq!(super::run_check_mode(&aot_wrapper, &coverage_args), 0);
        assert!(
            spec_dir.join("dot.txt.dump").exists(),
            "-dump dot.txt must produce dot.txt.dump without treating dot.txt as dot mode"
        );

        let cfg_cont = spec_dir.join("M41Cont.cfg");
        fs::write(
            &cfg_cont,
            "INIT Init\nNEXT Next\nCONSTANT DomC <- Nat\nINVARIANT InvCont\nVIEW MyView\nALIAS AliasOp\n",
        )
        .unwrap();
        let cont_args = args(&[
            "-deadlock",
            "-continue",
            "-difftrace",
            "-view",
            "-config",
            &cfg_cont.to_string_lossy(),
            &root_tla.to_string_lossy(),
        ]);
        assert_eq!(super::run_check_mode(&hir_wrapper, &cont_args), 0);
        assert_eq!(super::run_check_mode(&aot_wrapper, &cont_args), 0);

        let inv_args = args(&[
            "-deadlock",
            "-difftrace",
            "-view",
            "-config",
            &cfg_cont.to_string_lossy(),
            &root_tla.to_string_lossy(),
        ]);
        assert_eq!(super::run_check_mode(&hir_wrapper, &inv_args), 12);
        assert_eq!(super::run_check_mode(&aot_wrapper, &inv_args), 12);

        // 3. Direct library-style call test on an AOT binary with ASSUME/RecFunc/FuncCtor/ENABLED/Spec.
        let compiled_bin = super::ensure_aot_binary(
            &spec_dir,
            "M41Root",
            &[],
            Some(&aot_cache),
            Some(&root),
            false,
        );
        // Expected Spec failure when M41ExtHelper isn't in spec_dir without staging!
        assert!(matches!(compiled_bin, Err(super::AotError::Spec(_))));

        // And compiled test with -workers 2 & --module staging succeeds cleanly.
        let w2_args = args(&[
            "-workers",
            "2",
            "-deadlock",
            "-config",
            &cfg_ok.to_string_lossy(),
            &root_tla.to_string_lossy(),
        ]);
        let compiled_staged = {
            let (stage, staged_root) =
                super::stage_spec_and_modules("eistla_m41_direct", &root_tla, &aot_wrapper.modules)
                    .unwrap();
            super::ensure_aot_binary(
                stage.path(),
                &staged_root,
                &[],
                Some(&aot_cache),
                Some(&root),
                false,
            )
            .unwrap_or_else(|e| panic!("ensure_aot_binary staged failed: {}", e.into_message()))
        };
        let out_w2 = Command::new(&compiled_staged)
            .args(&w2_args)
            .output()
            .unwrap();
        assert_eq!(
            out_w2.status.code().unwrap_or(-1),
            0,
            "staged compiled binary failed: stdout={} stderr={}",
            String::from_utf8_lossy(&out_w2.stdout),
            String::from_utf8_lossy(&out_w2.stderr)
        );

        // 4. Direct library-mode verification of GeneratedSpec & FastSpecEvaluator on RecFunc/FuncCtor/ASSUME/ENABLED/expr solvers.
        let harness_dir = tmp_guard.path().join("gen_lib_harness");
        fs::create_dir_all(harness_dir.join("src")).unwrap();
        let loaded_lib = {
            let (stage, staged_root) =
                super::stage_spec_and_modules("eistla_m41_lib", &root_tla, &aot_wrapper.modules)
                    .unwrap();
            eistla_sema::load_module_graph(stage.path(), &staged_root, &[]).unwrap()
        };
        let lib_src = super::emit_rust_spec(&loaded_lib, &super::EmitOptions::library_only());
        fs::write(harness_dir.join("src").join("gen_spec.rs"), lib_src).unwrap();
        let fast_tla = spec_dir.join("M41FastDirect.tla");
        fs::write(
            &fast_tla,
            "\
---- MODULE M41FastDirect ----
EXTENDS Naturals
VARIABLE x
ASSUME 1 + 1 = 2
Init == x = 0
Next == x < 2 /\\ x' = x + 1
Inv == x < 10
====
",
        )
        .unwrap();
        let loaded_fast = eistla_sema::load_module_graph(&spec_dir, "M41FastDirect", &[]).unwrap();
        let fast_src = super::emit_rust_spec(
            &loaded_fast,
            &super::EmitOptions {
                struct_name: "FastDirectSpec".to_owned(),
                emit_main: false,
            },
        );
        fs::write(harness_dir.join("src").join("gen_fast.rs"), fast_src).unwrap();
        fs::write(
            harness_dir.join("Cargo.toml"),
            super::render_generated_cargo_toml("m41_lib_harness", "m41_lib_harness", Some(&root)),
        )
        .unwrap();
        let main_harness = r#"
mod gen_spec;
mod gen_fast;
use eistla_ir::{Bump, CfgFile, ConstBinding, HirExpr, SpecEvaluator, State, Value, Span};
use eistla_runtime::{FastEvalCtx, FastSpecEvaluator, RuntimeContext};
fn main() {
    // Part A: FastDirectSpec has needs_hir_fallback() == false -> GeneratedSpec routes through FastSpecEvaluator.
    {
        let fast_eval = gen_fast::FastDirectSpec::new();
        let fspec = fast_eval.spec_arc();
        let rt_fast = RuntimeContext::new(fspec.clone(), CfgFile::default(), [], 1).unwrap();
        assert!(!rt_fast.needs_hir_fallback());
        let se: &dyn SpecEvaluator = &fast_eval;
        assert!(se.eval_assume(&rt_fast, 0).unwrap());
        assert_eq!(se.eval_hir(&rt_fast, &HirExpr::Int(9), &[], None, false).unwrap(), Value::Int(9));
        let eistla_ir::OpBody::Expr(init_e) = fspec.find_op("Init").unwrap().body.clone() else { unreachable!() };
        let eistla_ir::OpBody::Expr(next_e) = fspec.find_op("Next").unwrap().body.clone() else { unreachable!() };
        let inits = se.generate_init_expr(&rt_fast, &init_e).unwrap();
        assert_eq!(inits, vec![State(Box::from([Value::Int(0)]))]);
        let trs = se.generate_next_expr(&rt_fast, &next_e, &inits[0]).unwrap();
        assert_eq!(trs.len(), 1);
        assert!(se.check_enabled(&rt_fast, &next_e, &inits[0]).unwrap());
        assert!(!se.check_enabled(&rt_fast, &next_e, &State(Box::from([Value::Int(2)]))).unwrap());
        assert!(se.eval_action_bool(&rt_fast, &next_e, &inits[0], &trs[0].state).unwrap());
        let act_err = se.eval_action_bool(&rt_fast, &HirExpr::Int(7), &inits[0], &trs[0].state).unwrap_err();
        assert_eq!(act_err.message(), "Action predicate must evaluate to BOOLEAN");
    }

    // Part B: Direct FastSpecEvaluator calls on RecFunc & all compound infinite FuncCtors.
    let eval = gen_spec::GeneratedSpec::new();
    let spec = eval.spec_arc();
    let cfg = CfgFile {
        constants: vec![ConstBinding::Substitute {
            lhs: "DomC".to_owned(),
            rhs: "MyNat".to_owned(),
            line: 1,
        }],
        specification: Some("Spec".to_owned()),
        ..CfgFile::default()
    };
    let rt = RuntimeContext::new(spec.clone(), cfg, [], 1).unwrap();
    let fast: &dyn FastSpecEvaluator = &eval;
    assert!(fast.supports_inline_expr_solvers());
    let fctx = FastEvalCtx::new(&rt, fast.static_shapes()).unwrap();
    let bump = Bump::new();
    for i in 0..spec.assumes.len() {
        assert!(fast.eval_assume_fast(&fctx, &bump, i).unwrap(), "assume {i} failed");
    }
    let fact_op = spec.find_op("Fact").unwrap().id;
    let fact_fn = fast.eval_op_fast(&fctx, &bump, None, fact_op, &[], None, false, &[]).unwrap();
    assert_eq!(fact_fn.apply_fast(eistla_ir::AVal::int(5), fctx.shapes(), &bump, Span::default()).unwrap().as_int(Span::default()).unwrap(), 120);
    for op_name in ["FSub", "FEven", "FDiff", "FFuncSetInf", "FIndirDom", "FDomLazy"] {
        let oid = spec.find_op(op_name).unwrap().id;
        let lf = fast.eval_op_fast(&fctx, &bump, None, oid, &[], None, false, &[]).unwrap();
        assert!(lf.is_func_like() && matches!(lf.to_value(fctx.shapes()), Value::LazyFunc(_)), "{op_name} must construct LazyFunc");
    }
    {
        let oid = spec.find_op("FLargeFilter").unwrap().id;
        let lf = fast.eval_op_fast(&fctx, &bump, None, oid, &[], None, false, &[]).unwrap();
        assert!(lf.is_func_like(), "FLargeFilter must construct a function");
        assert_eq!(lf.apply_fast(eistla_ir::AVal::int(3), fctx.shapes(), &bump, Span::default()).unwrap().as_int(Span::default()).unwrap(), 6);
        assert_eq!(lf.domain(fctx.shapes(), &bump, Span::default()).unwrap().cardinality(fctx.shapes(), &bump, Span::default()).unwrap(), 4);
    }
    let fsub = fast.eval_op_fast(&fctx, &bump, None, spec.find_op("FSub").unwrap().id, &[], None, false, &[]).unwrap();
    let key12 = eistla_ir::AVal::int_set((1u64 << 1) | (1u64 << 2));
    assert_eq!(fsub.apply_fast(key12, fctx.shapes(), &bump, Span::default()).unwrap().as_int(Span::default()).unwrap(), 1);
    let eistla_ir::OpBody::Expr(init_e) = spec.find_op("Init").unwrap().body.clone() else { unreachable!() };
    let eistla_ir::OpBody::Expr(next_e) = spec.find_op("Next").unwrap().body.clone() else { unreachable!() };
    let eistla_ir::OpBody::Expr(inv_e) = spec.find_op("Inv").unwrap().body.clone() else { unreachable!() };
    let mut inits = Vec::new();
    fast.generate_init_expr_fast(&fctx, &bump, &init_e, &mut |row| {
        inits.push(row.to_vec());
        Ok(true)
    }).unwrap();
    assert_eq!(inits.len(), 1);
    assert!(fast.check_enabled_fast(&fctx, &bump, None, &next_e, &inits[0]).unwrap());
    assert!(fast.eval_expr_fast(&fctx, &bump, None, &inv_e, &inits[0], None, false).unwrap().as_bool(Span::default()).unwrap());
    // And GeneratedSpec SpecEvaluator fallback when needs_hir_fallback() is true.
    let ev_ref: &dyn SpecEvaluator = &eval;
    assert_eq!(ev_ref.eval_hir(&rt, &HirExpr::Int(9), &[], None, false).unwrap(), Value::Int(9));
    let s0 = State(Box::from([Value::Int(0)]));
    let s1 = State(Box::from([Value::Int(1)]));
    assert!(ev_ref.check_enabled(&rt, &next_e, &s0).unwrap());
    assert!(ev_ref.eval_action_bool(&rt, &next_e, &s0, &s1).unwrap());
}
"#;
        fs::write(harness_dir.join("src").join("main.rs"), main_harness).unwrap();
        let target_dir = aot_cache.join("target");
        let build_out = Command::new("cargo")
            .arg("build")
            .arg("--manifest-path")
            .arg(harness_dir.join("Cargo.toml"))
            .env("CARGO_TARGET_DIR", &target_dir)
            .output()
            .unwrap();
        assert!(
            build_out.status.success(),
            "harness build failed: {}",
            String::from_utf8_lossy(&build_out.stderr)
        );
        let run_out = Command::new(target_dir.join("debug").join("m41_lib_harness"))
            .output()
            .unwrap();
        assert!(
            run_out.status.success(),
            "harness run failed: stderr={}",
            String::from_utf8_lossy(&run_out.stderr)
        );
    }

    #[cfg(not(eistla_bazel))]
    #[test]
    #[allow(clippy::too_many_lines)]
    fn m4_1_check_aot_random_subset_and_symmetry_parity() {
        use std::fs;
        use std::process::Command;

        let manifest_dir = PathBuf::from(env!("CARGO_MANIFEST_DIR"));
        let root = manifest_dir
            .ancestors()
            .nth(2)
            .expect("workspace root")
            .to_path_buf();
        let tmp_guard = super::TempDirGuard::create("eistla_aot_m41_rng").expect("temp dir");
        let aot_cache = tmp_guard.path().join("cache");
        let spec_dir = tmp_guard.path().join("specs");
        fs::create_dir_all(&spec_dir).unwrap();

        let args =
            |items: &[&str]| -> Vec<String> { items.iter().map(|s| (*s).to_owned()).collect() };
        let hir_wrapper = super::WrapperFlags {
            aot: false,
            no_cache: false,
            cache_dir: None,
            eistla_root: None,
            modules: Vec::new(),
            extern_modules: Vec::new(),
        };
        let aot_wrapper = super::WrapperFlags {
            aot: true,
            no_cache: false,
            cache_dir: Some(aot_cache.clone()),
            eistla_root: Some(root.clone()),
            modules: Vec::new(),
            extern_modules: Vec::new(),
        };

        // 1. Minimal RandomSubset(3, 1..10) safety violation: HIR vs AOT exit 12 & exact subset {2, 3, 5}.
        let rs_tla = spec_dir.join("M41RsBasic.tla");
        let rs_cfg = spec_dir.join("M41RsBasic.cfg");
        fs::write(
            &rs_tla,
            "\
---- MODULE M41RsBasic ----
EXTENDS Naturals, Randomization
VARIABLE x, s
Init == x = 0 /\\ s = {}
Next == x < 1 /\\ x' = x + 1 /\\ s' = RandomSubset(3, 1..10)
Inv == s # {2, 3, 5}
====
",
        )
        .unwrap();
        fs::write(&rs_cfg, "INIT Init\nNEXT Next\nINVARIANT Inv\n").unwrap();
        let rs_args = args(&[
            "-deadlock",
            "-config",
            &rs_cfg.to_string_lossy(),
            &rs_tla.to_string_lossy(),
        ]);
        assert_eq!(super::run_check_mode(&hir_wrapper, &rs_args), 12);
        assert_eq!(super::run_check_mode(&aot_wrapper, &rs_args), 12);
        let rs_bin = super::ensure_aot_binary(
            &spec_dir,
            "M41RsBasic",
            &[],
            Some(&aot_cache),
            Some(&root),
            false,
        )
        .unwrap_or_else(|e| panic!("ensure_aot_binary failed: {}", e.into_message()));
        let rs_out = Command::new(&rs_bin)
            .args([
                "-deadlock",
                "-config",
                &rs_cfg.to_string_lossy(),
                &rs_tla.to_string_lossy(),
            ])
            .output()
            .unwrap();
        assert_eq!(rs_out.status.code(), Some(12));
        let rs_stdout = String::from_utf8_lossy(&rs_out.stdout);
        assert!(
            rs_stdout.contains("s = {2, 3, 5}"),
            "expected s = {{2, 3, 5}} in AOT trace, got:\n{rs_stdout}"
        );
        assert!(
            rs_stdout.contains("2 states generated, 2 distinct states found"),
            "unexpected counts:\n{rs_stdout}"
        );

        // 2. SYMMETRY + RandomSubset(2, Nodes) + Trace (-workers 1): exact (13, 6) & trace parity.
        let sym_tla = spec_dir.join("M41SymRng3.tla");
        let sym_cfg = spec_dir.join("M41SymRng3.cfg");
        fs::write(
            &sym_tla,
            "\
---- MODULE M41SymRng3 ----
EXTENDS Naturals, Sequences, Randomization, TLCExt
CONSTANT Nodes
VARIABLE v1, v2, v3
Perms == Permutations(Nodes)
Init == v1 \\in Nodes /\\ v2 = {} /\\ v3 = 0
Next == v1' \\in Nodes /\\ v2' = RandomSubset(2, Nodes) /\\ v3' = Len(Trace)
Inv == v3 <= 3 /\\ v2 \\subseteq Nodes
====
",
        )
        .unwrap();
        fs::write(
            &sym_cfg,
            "CONSTANT Nodes = {n1, n2, n3}\nSYMMETRY Perms\nINIT Init\nNEXT Next\nINVARIANT Inv\n",
        )
        .unwrap();
        let sym_args = args(&[
            "-workers",
            "1",
            "-config",
            &sym_cfg.to_string_lossy(),
            &sym_tla.to_string_lossy(),
        ]);
        assert_eq!(super::run_check_mode(&hir_wrapper, &sym_args), 12);
        assert_eq!(super::run_check_mode(&aot_wrapper, &sym_args), 12);
        let sym_bin = super::ensure_aot_binary(
            &spec_dir,
            "M41SymRng3",
            &[],
            Some(&aot_cache),
            Some(&root),
            false,
        )
        .unwrap_or_else(|e| panic!("ensure_aot_binary failed: {}", e.into_message()));
        let sym_out = Command::new(&sym_bin)
            .args([
                "-workers",
                "1",
                "-config",
                &sym_cfg.to_string_lossy(),
                &sym_tla.to_string_lossy(),
            ])
            .output()
            .unwrap();
        assert_eq!(sym_out.status.code(), Some(12));
        let sym_stdout = String::from_utf8_lossy(&sym_out.stdout);
        assert!(
            sym_stdout.contains("13 states generated, 6 distinct states found"),
            "expected (13, 6) in AOT output, got:\n{sym_stdout}"
        );
        assert!(
            sym_stdout.contains("v2 = {n1, n2}") && sym_stdout.contains("v2 = {n1, n3}"),
            "expected matching trace states in AOT output, got:\n{sym_stdout}"
        );

        // 3. Init RandomSubset + RandomSetOfSubsets replay parity.
        let init_tla = spec_dir.join("M41InitRng.tla");
        let init_cfg = spec_dir.join("M41InitRng.cfg");
        fs::write(
            &init_tla,
            "\
---- MODULE M41InitRng ----
EXTENDS Naturals, Randomization
VARIABLE x, s, rs
Init == x = 0 /\\ s = RandomSubset(3, 1..10) /\\ rs = RandomSetOfSubsets(2, 2, 1..5)
Next == x < 1 /\\ x' = x + 1 /\\ s' = RandomSubset(2, 1..10) /\\ rs' = rs
Inv == x = 0
====
",
        )
        .unwrap();
        fs::write(&init_cfg, "INIT Init\nNEXT Next\nINVARIANT Inv\n").unwrap();
        let init_args = args(&[
            "-config",
            &init_cfg.to_string_lossy(),
            &init_tla.to_string_lossy(),
        ]);
        assert_eq!(super::run_check_mode(&hir_wrapper, &init_args), 12);
        assert_eq!(super::run_check_mode(&aot_wrapper, &init_args), 12);
        let init_bin = super::ensure_aot_binary(
            &spec_dir,
            "M41InitRng",
            &[],
            Some(&aot_cache),
            Some(&root),
            false,
        )
        .unwrap_or_else(|e| panic!("ensure_aot_binary failed: {}", e.into_message()));
        let init_out = Command::new(&init_bin)
            .args([
                "-config",
                &init_cfg.to_string_lossy(),
                &init_tla.to_string_lossy(),
            ])
            .output()
            .unwrap();
        assert_eq!(init_out.status.code(), Some(12));
        let init_stdout = String::from_utf8_lossy(&init_out.stdout);
        assert!(
            init_stdout.contains("s = {2, 3, 6}")
                && init_stdout.contains("rs = {{1, 2, 3, 4, 5}, {2, 4}}")
                && init_stdout.contains("s = {4, 5}"),
            "expected matching Init RNG replay in AOT trace, got:\n{init_stdout}"
        );
    }

    #[cfg(not(eistla_bazel))]
    #[test]
    #[allow(clippy::too_many_lines)]
    fn m4_1_check_aot_view_multi_init_and_next_rng_parity() {
        use std::fs;
        use std::process::Command;

        let manifest_dir = PathBuf::from(env!("CARGO_MANIFEST_DIR"));
        let root = manifest_dir
            .ancestors()
            .nth(2)
            .expect("workspace root")
            .to_path_buf();
        let tmp_guard = super::TempDirGuard::create("eistla_aot_m41_view_rng").expect("temp dir");
        let aot_cache = tmp_guard.path().join("cache");
        let spec_dir = tmp_guard.path().join("specs");
        fs::create_dir_all(&spec_dir).unwrap();

        let args =
            |items: &[&str]| -> Vec<String> { items.iter().map(|s| (*s).to_owned()).collect() };
        let hir_wrapper = super::WrapperFlags {
            aot: false,
            no_cache: false,
            cache_dir: None,
            eistla_root: None,
            modules: Vec::new(),
            extern_modules: Vec::new(),
        };
        let aot_wrapper = super::WrapperFlags {
            aot: true,
            no_cache: false,
            cache_dir: Some(aot_cache.clone()),
            eistla_root: Some(root.clone()),
            modules: Vec::new(),
            extern_modules: Vec::new(),
        };

        // 1. view_multi_init_exit_div: multi-init RandomSubset + VIEW RandomSubset exits 0 with (5, 5).
        let ok_tla = spec_dir.join("M41ViewMultiInitOk.tla");
        let ok_cfg = spec_dir.join("M41ViewMultiInitOk.cfg");
        fs::write(
            &ok_tla,
            "\
---- MODULE M41ViewMultiInitOk ----
EXTENDS Naturals, Randomization
VARIABLE x, s
Init == x \\in 1..4 /\\ s = RandomSubset(3, 1..10)
Next == x = 4 /\\ x' = x + 1 /\\ s' = s
V == <<x, RandomSubset(2, 1..10)>>
Inv == (x = 4) => (s = {2, 4, 10})
====
",
        )
        .unwrap();
        fs::write(&ok_cfg, "INIT Init\nNEXT Next\nVIEW V\nINVARIANT Inv\n").unwrap();
        let ok_args = args(&[
            "-deadlock",
            "-workers",
            "1",
            "-config",
            &ok_cfg.to_string_lossy(),
            &ok_tla.to_string_lossy(),
        ]);
        assert_eq!(super::run_check_mode(&hir_wrapper, &ok_args), 0);
        assert_eq!(super::run_check_mode(&aot_wrapper, &ok_args), 0);
        let ok_bin = super::ensure_aot_binary(
            &spec_dir,
            "M41ViewMultiInitOk",
            &[],
            Some(&aot_cache),
            Some(&root),
            false,
        )
        .unwrap_or_else(|e| panic!("ensure_aot_binary failed: {}", e.into_message()));
        let ok_out = Command::new(&ok_bin)
            .args([
                "-deadlock",
                "-workers",
                "1",
                "-config",
                &ok_cfg.to_string_lossy(),
                &ok_tla.to_string_lossy(),
            ])
            .output()
            .unwrap();
        assert_eq!(ok_out.status.code(), Some(0));
        let ok_stdout = String::from_utf8_lossy(&ok_out.stdout);
        assert!(
            ok_stdout.contains("5 states generated, 5 distinct states found"),
            "expected (5, 5) in AOT output, got:\n{ok_stdout}"
        );

        // 2. rng_in_view_and_multi_init: multi-init RandomSubset + VIEW RandomSubset + Next RandomSubset
        //    must exit 12 with consistent trace: State 1 (x=4, s={2, 4, 10}) -> State 2 (x=5, s={2, 9}).
        let inv_tla = spec_dir.join("M41ViewMultiInitInv.tla");
        let inv_cfg = spec_dir.join("M41ViewMultiInitInv.cfg");
        fs::write(
            &inv_tla,
            "\
---- MODULE M41ViewMultiInitInv ----
EXTENDS Naturals, Randomization
VARIABLE x, s
Init == x \\in 1..4 /\\ s = RandomSubset(3, 1..10)
Next == x = 4 /\\ x' = x + 1 /\\ s' = RandomSubset(2, 1..10)
V == <<x, RandomSubset(2, 1..10)>>
Inv == x < 5
====
",
        )
        .unwrap();
        fs::write(&inv_cfg, "INIT Init\nNEXT Next\nVIEW V\nINVARIANT Inv\n").unwrap();
        let inv_args = args(&[
            "-deadlock",
            "-workers",
            "1",
            "-config",
            &inv_cfg.to_string_lossy(),
            &inv_tla.to_string_lossy(),
        ]);
        assert_eq!(super::run_check_mode(&hir_wrapper, &inv_args), 12);
        assert_eq!(super::run_check_mode(&aot_wrapper, &inv_args), 12);
        let inv_bin = super::ensure_aot_binary(
            &spec_dir,
            "M41ViewMultiInitInv",
            &[],
            Some(&aot_cache),
            Some(&root),
            false,
        )
        .unwrap_or_else(|e| panic!("ensure_aot_binary failed: {}", e.into_message()));
        let inv_out = Command::new(&inv_bin)
            .args([
                "-deadlock",
                "-workers",
                "1",
                "-config",
                &inv_cfg.to_string_lossy(),
                &inv_tla.to_string_lossy(),
            ])
            .output()
            .unwrap();
        assert_eq!(inv_out.status.code(), Some(12));
        let inv_stdout = String::from_utf8_lossy(&inv_out.stdout);
        assert!(
            inv_stdout.contains("x = 4")
                && inv_stdout.contains("s = {2, 4, 10}")
                && inv_stdout.contains("x = 5")
                && inv_stdout.contains("s = {2, 9}")
                && inv_stdout.contains("5 states generated, 5 distinct states found"),
            "expected consistent VIEW+multi-init RNG trace in AOT output, got:\n{inv_stdout}"
        );

        // 3. VIEW + Next both drawing RandomSubset across multiple steps.
        let vn_tla = spec_dir.join("M41ViewNextRng.tla");
        let vn_cfg = spec_dir.join("M41ViewNextRng.cfg");
        fs::write(
            &vn_tla,
            "\
---- MODULE M41ViewNextRng ----
EXTENDS Naturals, Randomization
VARIABLE x, s
Init == x = 0 /\\ s = {}
Next == x < 3 /\\ x' = x + 1 /\\ s' = RandomSubset(3, 1..10)
V == <<x, RandomSubset(2, 1..10)>>
Inv == x < 3
====
",
        )
        .unwrap();
        fs::write(&vn_cfg, "INIT Init\nNEXT Next\nVIEW V\nINVARIANT Inv\n").unwrap();
        let vn_args = args(&[
            "-deadlock",
            "-workers",
            "1",
            "-config",
            &vn_cfg.to_string_lossy(),
            &vn_tla.to_string_lossy(),
        ]);
        assert_eq!(super::run_check_mode(&hir_wrapper, &vn_args), 12);
        assert_eq!(super::run_check_mode(&aot_wrapper, &vn_args), 12);
    }

    #[cfg(not(eistla_bazel))]
    #[test]
    #[allow(clippy::too_many_lines)]
    fn m5_challenger_bug2_bug3_bug4_bug5_aot_and_hir_parity() {
        use std::fs;
        use std::process::Command;

        let manifest_dir = PathBuf::from(env!("CARGO_MANIFEST_DIR"));
        let root = manifest_dir
            .ancestors()
            .nth(2)
            .expect("workspace root")
            .to_path_buf();
        let tmp_guard = super::TempDirGuard::create("eistla_aot_m5_challenger").expect("temp dir");
        let aot_cache = tmp_guard.path().join("cache");
        let spec_dir = tmp_guard.path().join("specs");
        fs::create_dir_all(&spec_dir).unwrap();

        let args =
            |items: &[&str]| -> Vec<String> { items.iter().map(|s| (*s).to_owned()).collect() };
        let hir_wrapper = super::WrapperFlags {
            aot: false,
            no_cache: false,
            cache_dir: None,
            eistla_root: None,
            modules: Vec::new(),
            extern_modules: Vec::new(),
        };
        let aot_wrapper = super::WrapperFlags {
            aot: true,
            no_cache: true,
            cache_dir: Some(aot_cache.clone()),
            eistla_root: Some(root.clone()),
            modules: Vec::new(),
            extern_modules: Vec::new(),
        };

        // Bug 2: Action-context out-of-domain FuncDef application (1-arg and 2-arg) exits 75.
        for (name, body) in [
            (
                "Bug2FuncDef1Arg",
                "N[k \\in 1..2] == k\nInit == x = 0\nNext == x = 0 /\\ x' = N[99]",
            ),
            (
                "Bug2FuncDef2Arg",
                "M[i \\in 1..2, s \\in {\"a\", \"b\"}] == i\nInit == x = 0\nNext == x = 0 /\\ x' = M[1, \"c\"]",
            ),
        ] {
            let tla = spec_dir.join(format!("{name}.tla"));
            let cfg = spec_dir.join(format!("{name}.cfg"));
            fs::write(
                &tla,
                format!("---- MODULE {name} ----\nEXTENDS Naturals\nVARIABLE x\n{body}\n====\n"),
            )
            .unwrap();
            fs::write(&cfg, "INIT Init\nNEXT Next\nCHECK_DEADLOCK FALSE\n").unwrap();
            let cli_args = args(&["-config", &cfg.to_string_lossy(), &tla.to_string_lossy()]);
            assert_eq!(
                super::run_check_mode(&hir_wrapper, &cli_args),
                75,
                "{name} HIR"
            );
            assert_eq!(
                super::run_check_mode(&aot_wrapper, &cli_args),
                75,
                "{name} AOT"
            );
        }

        // Bug 3a/3b/3c: SetPred Cardinality (>1M base), SetPred = {} (empty TRUE, >1M error 75), FuncSet streaming.
        {
            let tla = spec_dir.join("Bug3SetPredOk.tla");
            let cfg = spec_dir.join("Bug3SetPredOk.cfg");
            fs::write(
                &tla,
                "\
---- MODULE Bug3SetPredOk ----
EXTENDS Naturals, FiniteSets
VARIABLE x
Base == [a: 0..1000, b: 0..1000]
SmallPred == {p \\in Base : p.a = 0 /\\ p.b = 0}
MidPred == {p \\in Base : p.a = 0 /\\ p.b >= 0}
EmptyPred == {p \\in Base : p.a < 0}
FuncPred == {g \\in [1..21 -> {0, 1}] : \\A i \\in 2..21 : g[i] = 0}
Init == x = 0
Next == x = 0 /\\ x' = 1
Inv ==
    /\\ Cardinality(SmallPred) = 1
    /\\ Cardinality(MidPred) = 1001
    /\\ EmptyPred = {}
    /\\ Cardinality(FuncPred) = 2
====
",
            )
            .unwrap();
            fs::write(
                &cfg,
                "INIT Init\nNEXT Next\nINVARIANT Inv\nCHECK_DEADLOCK FALSE\n",
            )
            .unwrap();
            let cli_args = args(&["-config", &cfg.to_string_lossy(), &tla.to_string_lossy()]);
            assert_eq!(
                super::run_check_mode(&hir_wrapper, &cli_args),
                0,
                "Bug3Ok HIR"
            );
            assert_eq!(
                super::run_check_mode(&aot_wrapper, &cli_args),
                0,
                "Bug3Ok AOT"
            );

            let tla_err = spec_dir.join("Bug3SetPredNonEmptyEqEmpty.tla");
            let cfg_err = spec_dir.join("Bug3SetPredNonEmptyEqEmpty.cfg");
            fs::write(
                &tla_err,
                "\
---- MODULE Bug3SetPredNonEmptyEqEmpty ----
EXTENDS Naturals
VARIABLE x
Base == [a: 0..1000, b: 0..1000]
FullPred == {p \\in Base : p.a >= 0}
Init == x = 0
Next == x' = x
Inv == FullPred = {}
====
",
            )
            .unwrap();
            fs::write(
                &cfg_err,
                "INIT Init\nNEXT Next\nINVARIANT Inv\nCHECK_DEADLOCK FALSE\n",
            )
            .unwrap();
            let err_args = args(&[
                "-config",
                &cfg_err.to_string_lossy(),
                &tla_err.to_string_lossy(),
            ]);
            assert_eq!(
                super::run_check_mode(&hir_wrapper, &err_args),
                75,
                "Bug3Err HIR"
            );
            assert_eq!(
                super::run_check_mode(&aot_wrapper, &err_args),
                75,
                "Bug3Err AOT"
            );
        }

        // Bug 4: Asymmetric Init with SYMMETRY Permutations({a, b}) and liveness must exit 0.
        {
            let tla = spec_dir.join("Bug4AsymInitSym.tla");
            let cfg = spec_dir.join("Bug4AsymInitSym.cfg");
            fs::write(
                &tla,
                "\
---- MODULE Bug4AsymInitSym ----
EXTENDS Naturals, TLC
CONSTANT a, b
VARIABLE x, y
Sym == Permutations({a, b})
Init == x = a /\\ y = 0
Next == x' = x /\\ y' = (IF y = 0 THEN 1 ELSE 0)
Spec == Init /\\ [][Next]_<<x, y>> /\\ WF_<<x, y>>(Next)
Prop == (y = 0) ~> (x = a /\\ y = 1)
====
",
            )
            .unwrap();
            fs::write(
                &cfg,
                "SPECIFICATION Spec\nCONSTANT a = a\nCONSTANT b = b\nSYMMETRY Sym\nPROPERTY Prop\nCHECK_DEADLOCK FALSE\n",
            )
            .unwrap();
            let cli_args = args(&["-config", &cfg.to_string_lossy(), &tla.to_string_lossy()]);
            assert_eq!(
                super::run_check_mode(&hir_wrapper, &cli_args),
                0,
                "Bug4 HIR"
            );
            assert_eq!(
                super::run_check_mode(&aot_wrapper, &cli_args),
                0,
                "Bug4 AOT"
            );
        }

        // Bug 5: Higher-order ApplyVar(UNCHANGED) preserves StateVar thunk target in AOT Next solver.
        {
            let tla = spec_dir.join("Bug5ApplyVarUnchanged.tla");
            let cfg = spec_dir.join("Bug5ApplyVarUnchanged.cfg");
            fs::write(
                &tla,
                "\
---- MODULE Bug5ApplyVarUnchanged ----
EXTENDS Naturals
VARIABLE x
ApplyVar(Op(_)) == Op(x)
Init == x = 0
Next == ApplyVar(UNCHANGED)
Inv == x = 0
====
",
            )
            .unwrap();
            fs::write(
                &cfg,
                "INIT Init\nNEXT Next\nINVARIANT Inv\nCHECK_DEADLOCK FALSE\n",
            )
            .unwrap();
            let cli_args = args(&["-config", &cfg.to_string_lossy(), &tla.to_string_lossy()]);
            assert_eq!(
                super::run_check_mode(&hir_wrapper, &cli_args),
                0,
                "Bug5 HIR"
            );
            let bin = super::ensure_aot_binary(
                &spec_dir,
                "Bug5ApplyVarUnchanged",
                &[],
                Some(&aot_cache),
                Some(&root),
                false,
            )
            .unwrap_or_else(|e| panic!("ensure_aot_binary failed: {}", e.into_message()));
            let out = Command::new(&bin)
                .args(["-config", &cfg.to_string_lossy(), &tla.to_string_lossy()])
                .output()
                .unwrap();
            assert_eq!(out.status.code(), Some(0), "Bug5 AOT binary failed");
        }
    }

    #[cfg(not(eistla_bazel))]
    #[test]
    #[allow(clippy::too_many_lines)]
    fn f6_tier5_aot_and_hir_parity() {
        use std::fs;

        let manifest_dir = PathBuf::from(env!("CARGO_MANIFEST_DIR"));
        let root = manifest_dir
            .ancestors()
            .nth(2)
            .expect("workspace root")
            .to_path_buf();
        let tmp_guard = super::TempDirGuard::create("eistla_aot_f6_tier5").expect("temp dir");
        let aot_cache = tmp_guard.path().join("cache");
        let spec_dir = tmp_guard.path().join("specs");
        fs::create_dir_all(&spec_dir).unwrap();

        let args =
            |items: &[&str]| -> Vec<String> { items.iter().map(|s| (*s).to_owned()).collect() };
        let hir_wrapper = super::WrapperFlags {
            aot: false,
            no_cache: false,
            cache_dir: None,
            eistla_root: None,
            modules: Vec::new(),
            extern_modules: Vec::new(),
        };
        let aot_wrapper = super::WrapperFlags {
            aot: true,
            no_cache: true,
            cache_dir: Some(aot_cache),
            eistla_root: Some(root),
            modules: Vec::new(),
            extern_modules: Vec::new(),
        };

        // Finding 1: match_in_domain_local_cond -> get_opt_expr enforces TLC key comparability.
        for (name, src, cfg_text) in [
            (
                "E1MinGetOptLocalBypass",
                "\
---- MODULE E1MinGetOptLocalBypass ----
EXTENDS Naturals
VARIABLE f
Init == f = [a \\in 1..2 |-> 10]
Next == f' = f
Inv == LET k == \"bad\" IN (IF k \\in DOMAIN f THEN f[k] ELSE 0) = 0
====
",
                "INIT Init\nNEXT Next\nINVARIANT Inv\n",
            ),
            (
                "D1BagAddNextErr",
                "\
---- MODULE D1BagAddNextErr ----
EXTENDS Bags, BagsExt, Naturals
VARIABLE b
Init == b = SetToBag({1})
Next == b' = BagAdd(b, 2 :> 1)
====
",
                "INIT Init\nNEXT Next\nCHECK_DEADLOCK FALSE\n",
            ),
        ] {
            let tla = spec_dir.join(format!("{name}.tla"));
            let cfg = spec_dir.join(format!("{name}.cfg"));
            fs::write(&tla, src).unwrap();
            fs::write(&cfg, cfg_text).unwrap();
            let cli_args = args(&["-config", &cfg.to_string_lossy(), &tla.to_string_lossy()]);
            assert_eq!(
                super::run_check_mode(&hir_wrapper, &cli_args),
                75,
                "{name} HIR"
            );
            assert_eq!(
                super::run_check_mode(&aot_wrapper, &cli_args),
                75,
                "{name} AOT"
            );
        }

        // Finding 3: Reals expressions inside integer-typed Range bounds in HIR and AOT.
        {
            let tla = spec_dir.join("F6RealsEmitInt.tla");
            let cfg = spec_dir.join("F6RealsEmitInt.cfg");
            fs::write(
                &tla,
                "\
---- MODULE F6RealsEmitInt ----
EXTENDS Reals
VARIABLE x
Init == x = 1
Next == x' = x
Inv == ((1 .. ((x / 2) + (x / 2))) = {1}) /\\ ((1 .. ((x / 2) ^ (-1))) = {1, 2})
====
",
            )
            .unwrap();
            fs::write(
                &cfg,
                "INIT Init\nNEXT Next\nINVARIANT Inv\nCHECK_DEADLOCK FALSE\n",
            )
            .unwrap();
            let cli_args = args(&["-config", &cfg.to_string_lossy(), &tla.to_string_lossy()]);
            assert_eq!(
                super::run_check_mode(&hir_wrapper, &cli_args),
                0,
                "F6RealsEmitInt HIR"
            );
            assert_eq!(
                super::run_check_mode(&aot_wrapper, &cli_args),
                0,
                "F6RealsEmitInt AOT"
            );
        }

        // Finding 2: Deep 45,000-state finite liveness chain in AOT (default deadlock & -deadlock).
        {
            let tla = spec_dir.join("F6DeepLivenessChain.tla");
            let cfg = spec_dir.join("F6DeepLivenessChain.cfg");
            fs::write(
                &tla,
                "\
---- MODULE F6DeepLivenessChain ----
EXTENDS Integers
VARIABLE x
Init == x = 0
Next == x < 45000 /\\ x' = x + 1
Spec == Init /\\ [][Next]_x /\\ WF_x(Next)
Prop == <>(x = 45000)
====
",
            )
            .unwrap();
            fs::write(&cfg, "SPECIFICATION Spec\nPROPERTY Prop\n").unwrap();
            let dl_args = args(&["-config", &cfg.to_string_lossy(), &tla.to_string_lossy()]);
            assert_eq!(
                super::run_check_mode(&aot_wrapper, &dl_args),
                11,
                "F6DeepLivenessChain deadlock AOT"
            );
            let nodl_args = args(&[
                "-deadlock",
                "-config",
                &cfg.to_string_lossy(),
                &tla.to_string_lossy(),
            ]);
            assert_eq!(
                super::run_check_mode(&aot_wrapper, &nodl_args),
                0,
                "F6DeepLivenessChain -deadlock AOT"
            );
        }

        // Finding 7.3: 0 ^ 0 is undefined in HIR and AOT (exits 75).
        {
            let tla = spec_dir.join("F6ZeroPowZero.tla");
            let cfg = spec_dir.join("F6ZeroPowZero.cfg");
            fs::write(
                &tla,
                "\
---- MODULE F6ZeroPowZero ----
EXTENDS Integers
VARIABLE x
Init == x = 0
Next == x' = x
Inv == (0 ^ 0) = 1
====
",
            )
            .unwrap();
            fs::write(
                &cfg,
                "INIT Init\nNEXT Next\nINVARIANT Inv\nCHECK_DEADLOCK FALSE\n",
            )
            .unwrap();
            let cli_args = args(&["-config", &cfg.to_string_lossy(), &tla.to_string_lossy()]);
            assert_eq!(
                super::run_check_mode(&hir_wrapper, &cli_args),
                75,
                "ZeroPowZero HIR"
            );
            assert_eq!(
                super::run_check_mode(&aot_wrapper, &cli_args),
                75,
                "ZeroPowZero AOT"
            );
        }

        // Iter 2 Gap 1: Underspecified Next (direct and dynamic IF) returns 75 in HIR and AOT.
        for (name, src) in [
            (
                "F6Iter2UnderspecDirect",
                "\
---- MODULE F6Iter2UnderspecDirect ----
VARIABLE x, y
Init == x = 0 /\\ y = 0
Next == x' = 1
====
",
            ),
            (
                "F6Iter2UnderspecDyn",
                "\
---- MODULE F6Iter2UnderspecDyn ----
EXTENDS Naturals
VARIABLE x, y
Init == x = 0 /\\ y = 0
Step == IF x = 0 THEN x' = 1 ELSE (x' = 1 /\\ y' = 0)
Next == Step
====
",
            ),
        ] {
            let tla = spec_dir.join(format!("{name}.tla"));
            let cfg = spec_dir.join(format!("{name}.cfg"));
            fs::write(&tla, src).unwrap();
            fs::write(&cfg, "INIT Init\nNEXT Next\nCHECK_DEADLOCK FALSE\n").unwrap();
            let cli_args = args(&["-config", &cfg.to_string_lossy(), &tla.to_string_lossy()]);
            assert_eq!(
                super::run_check_mode(&hir_wrapper, &cli_args),
                75,
                "{name} HIR"
            );
            assert_eq!(
                super::run_check_mode(&aot_wrapper, &cli_args),
                75,
                "{name} AOT"
            );
        }

        // Iter 2 Gap 2: >16-element nested Tuple / Record / Set-of-Sets / DOMAIN mismatches -> 75.
        for (name, inv) in [
            (
                "F6Iter2Large20TupleHit",
                "<<10, 2>> \\in ({<<j, 2>> : j \\in 0..19} \\cup {<<10, \"a\">>})",
            ),
            (
                "F6Iter2Large20TupleMiss",
                "<<99, 2>> \\in ({<<j, 2>> : j \\in 0..19} \\cup {<<10, \"a\">>})",
            ),
            (
                "F6Iter2Large20RecMiss",
                "[a |-> 99, b |-> 2] \\in ({[a |-> j, b |-> 2] : j \\in 0..19} \\cup {[a |-> 10, b |-> \"a\"]})",
            ),
            (
                "F6Iter2Large20SetOfSets",
                "{99} \\in ({{j} : j \\in 0..19} \\cup {{\"a\"}})",
            ),
            (
                "F6Iter2Large20DomTuple",
                "<<99, 2>> \\in DOMAIN ([p \\in ({<<j, 2>> : j \\in 0..19} \\cup {<<10, \"a\">>}) |-> 1])",
            ),
        ] {
            let tla = spec_dir.join(format!("{name}.tla"));
            let cfg = spec_dir.join(format!("{name}.cfg"));
            fs::write(
                &tla,
                format!(
                    "\
---- MODULE {name} ----
EXTENDS Integers
VARIABLE x
Init == x = 0
Next == UNCHANGED x
Inv == {inv}
====
"
                ),
            )
            .unwrap();
            fs::write(
                &cfg,
                "INIT Init\nNEXT Next\nINVARIANT Inv\nCHECK_DEADLOCK FALSE\n",
            )
            .unwrap();
            let cli_args = args(&["-config", &cfg.to_string_lossy(), &tla.to_string_lossy()]);
            assert_eq!(
                super::run_check_mode(&hir_wrapper, &cli_args),
                75,
                "{name} HIR"
            );
            assert_eq!(
                super::run_check_mode(&aot_wrapper, &cli_args),
                75,
                "{name} AOT"
            );
        }

        // Iter 2 Gap 3: 3000-operator chain passes (0) without stack overflow in HIR and AOT.
        {
            use std::fmt::Write as _;
            let tla = spec_dir.join("F6Iter2Chain3000.tla");
            let cfg = spec_dir.join("F6Iter2Chain3000.cfg");
            let mut src =
                String::from("---- MODULE F6Iter2Chain3000 ----\nEXTENDS Integers\nOp0 == 1\n");
            for i in 1..=3000 {
                let _ = writeln!(src, "Op{i} == Op{}", i - 1);
            }
            src.push_str(
                "VARIABLE x\nInit == x = Op3000\nNext == UNCHANGED x\nInv == x = 1\n====\n",
            );
            fs::write(&tla, src).unwrap();
            fs::write(
                &cfg,
                "INIT Init\nNEXT Next\nINVARIANT Inv\nCHECK_DEADLOCK FALSE\n",
            )
            .unwrap();
            let cli_args = args(&["-config", &cfg.to_string_lossy(), &tla.to_string_lossy()]);
            assert_eq!(
                super::run_check_mode(&hir_wrapper, &cli_args),
                0,
                "F6Iter2Chain3000 HIR"
            );
            assert_eq!(
                super::run_check_mode(&aot_wrapper, &cli_args),
                0,
                "F6Iter2Chain3000 AOT"
            );
        }

        // Iter 2 Gap 4: Unused temporal theorem w/ proof in parameterized INSTANCE passes (0),
        // while referencing that theorem fails (150) across HIR and AOT.
        {
            let base_tla = spec_dir.join("F6Iter2PassObv.tla");
            fs::write(
                &base_tla,
                "\
---- MODULE F6Iter2PassObv ----
CONSTANT C
Foo == C
THEOREM T == [](C = 0) OBVIOUS
====
",
            )
            .unwrap();
            let ok_tla = spec_dir.join("F6Iter2PassMain.tla");
            let ok_cfg = spec_dir.join("F6Iter2PassMain.cfg");
            fs::write(
                &ok_tla,
                "\
---- MODULE F6Iter2PassMain ----
EXTENDS Integers
VARIABLE y
I(C) == INSTANCE F6Iter2PassObv
Init == y = 0
Next == UNCHANGED y
Inv == I(y)!Foo = 0
====
",
            )
            .unwrap();
            fs::write(
                &ok_cfg,
                "INIT Init\nNEXT Next\nINVARIANT Inv\nCHECK_DEADLOCK FALSE\n",
            )
            .unwrap();
            let ok_args = args(&[
                "-config",
                &ok_cfg.to_string_lossy(),
                &ok_tla.to_string_lossy(),
            ]);
            assert_eq!(
                super::run_check_mode(&hir_wrapper, &ok_args),
                0,
                "F6Iter2PassMain HIR"
            );
            assert_eq!(
                super::run_check_mode(&aot_wrapper, &ok_args),
                0,
                "F6Iter2PassMain AOT"
            );

            let bad_tla = spec_dir.join("F6Iter2UsedThmMain.tla");
            let bad_cfg = spec_dir.join("F6Iter2UsedThmMain.cfg");
            fs::write(
                &bad_tla,
                "\
---- MODULE F6Iter2UsedThmMain ----
EXTENDS Integers
VARIABLE y
I(C) == INSTANCE F6Iter2PassObv
Init == y = 0
Next == UNCHANGED y
Prop == I(y)!T
====
",
            )
            .unwrap();
            fs::write(
                &bad_cfg,
                "INIT Init\nNEXT Next\nPROPERTY Prop\nCHECK_DEADLOCK FALSE\n",
            )
            .unwrap();
            let bad_args = args(&[
                "-config",
                &bad_cfg.to_string_lossy(),
                &bad_tla.to_string_lossy(),
            ]);
            assert_eq!(
                super::run_check_mode(&hir_wrapper, &bad_args),
                150,
                "F6Iter2UsedThmMain HIR"
            );
            assert_eq!(
                super::run_check_mode(&aot_wrapper, &bad_args),
                150,
                "F6Iter2UsedThmMain AOT"
            );
        }

        // Iter 2b Findings 1 & 2: Finite Union/Intersect/SetDiff and DOMAIN hetero keys parity.
        for (name, has_mv, inv, expected_rc) in [
            (
                "F6Iter2bNotInUnionHetero",
                true,
                "~(mv \\in ({1, 2} \\cup {\"a\"}))",
                75,
            ),
            (
                "F6Iter2bInUnionHetero",
                true,
                "mv \\in ({1, 2} \\cup {\"a\"})",
                75,
            ),
            (
                "F6Iter2bUnionDomain",
                true,
                "LET f == [i \\in {1, 2} |-> i] IN mv \\in (DOMAIN f \\cup {\"a\"})",
                75,
            ),
            (
                "F6Iter2bNotInCapHetero",
                true,
                "~(mv \\in ({1, 2} \\cap {\"a\"}))",
                75,
            ),
            (
                "F6Iter2bNotInNatCapStr",
                true,
                "~(mv \\in (Nat \\cap {\"a\"}))",
                75,
            ),
            (
                "F6Iter2bNotInDiffHetero",
                true,
                "~(mv \\in ({1, 2} \\ {\"a\"}))",
                75,
            ),
            (
                "F6Iter2bNotInNatDiffStr",
                true,
                "~(mv \\in (Nat \\ {\"a\"}))",
                0,
            ),
            (
                "F6Iter2bNotInNatUnionStr",
                true,
                "~(mv \\in (Nat \\cup {\"a\"}))",
                0,
            ),
            (
                "F6Iter2bNotInSeqUnionStr",
                true,
                "~(mv \\in (Seq({1}) \\cup {\"a\"}))",
                0,
            ),
        ] {
            let tla = spec_dir.join(format!("{name}.tla"));
            let cfg = spec_dir.join(format!("{name}.cfg"));
            let const_decl = if has_mv { "CONSTANT mv\n" } else { "" };
            let const_cfg = if has_mv { "CONSTANT mv = mv\n" } else { "" };
            fs::write(
                &tla,
                format!(
                    "\
---- MODULE {name} ----
EXTENDS Integers, Sequences
{const_decl}VARIABLE x
Init == x = 0
Next == UNCHANGED x
Inv == {inv}
====
"
                ),
            )
            .unwrap();
            fs::write(
                &cfg,
                format!("{const_cfg}INIT Init\nNEXT Next\nINVARIANT Inv\nCHECK_DEADLOCK FALSE\n"),
            )
            .unwrap();
            let cli_args = args(&["-config", &cfg.to_string_lossy(), &tla.to_string_lossy()]);
            assert_eq!(
                super::run_check_mode(&hir_wrapper, &cli_args),
                expected_rc,
                "{name} HIR"
            );
            assert_eq!(
                super::run_check_mode(&aot_wrapper, &cli_args),
                expected_rc,
                "{name} AOT"
            );
        }

        // Iter 2b Finding 2: AVal::domain on TAG_FUNC with heterogeneous keys returns 75.
        {
            let tla = spec_dir.join("F6Iter2bDomainHeteroKeys.tla");
            let cfg = spec_dir.join("F6Iter2bDomainHeteroKeys.cfg");
            fs::write(
                &tla,
                "\
---- MODULE F6Iter2bDomainHeteroKeys ----
EXTENDS Integers, FiniteSets
VARIABLE x
Init == x = [t \\in {<<1, 2>>, <<1, \"a\">>} |-> 1]
Next == UNCHANGED x
Inv == Cardinality(DOMAIN x) = 2
====
",
            )
            .unwrap();
            fs::write(
                &cfg,
                "INIT Init\nNEXT Next\nINVARIANT Inv\nCHECK_DEADLOCK FALSE\n",
            )
            .unwrap();
            let cli_args = args(&["-config", &cfg.to_string_lossy(), &tla.to_string_lossy()]);
            assert_eq!(
                super::run_check_mode(&hir_wrapper, &cli_args),
                75,
                "F6Iter2bDomainHeteroKeys HIR"
            );
            assert_eq!(
                super::run_check_mode(&aot_wrapper, &cli_args),
                75,
                "F6Iter2bDomainHeteroKeys AOT"
            );
        }

        // Iter 3 Findings 1, 2, 3, 4, 5: HIR + AOT CLI end-to-end parity.
        for (name, has_mv, inv, expected_rc) in [
            ("F6Iter3NotMvInSub", true, "~(mv \\in SUBSET {1})", 75),
            (
                "F6Iter3NotMvInSubUnionStr",
                true,
                "~(mv \\in (SUBSET {1} \\cup {\"a\"}))",
                75,
            ),
            (
                "F6Iter3MvInSubNatUnionMv",
                true,
                "mv \\in (SUBSET Nat \\cup {mv})",
                0,
            ),
            (
                "F6Iter3MvInMvUnionSubNat",
                true,
                "mv \\in ({mv} \\cup SUBSET Nat)",
                0,
            ),
            ("F6Iter3StrInCross", false, "~(\"a\" \\in ({1} \\X {2}))", 0),
            (
                "F6Iter3CrossCapStr",
                true,
                "~(mv \\in (({1} \\X {2}) \\cap {\"a\"})) /\\ Cardinality(({1} \\X {2}) \\cap {\"a\"}) = 0",
                0,
            ),
            (
                "F6Iter3CrossDiffStr",
                true,
                "~(mv \\in (({1} \\X {2}) \\ {\"a\"}))",
                0,
            ),
            (
                "F6Iter3FuncDiffStr",
                true,
                "~(mv \\in (([{1} -> {2}]) \\ {\"a\"}))",
                0,
            ),
            (
                "F6Iter3RecDiffStr",
                true,
                "~(mv \\in ([a : {1}] \\ {\"a\"}))",
                0,
            ),
            (
                "F6Iter3CrossDiffCard",
                false,
                "Cardinality(({1} \\X {2}) \\ {\"a\"}) = 1",
                75,
            ),
        ] {
            let tla = spec_dir.join(format!("{name}.tla"));
            let cfg = spec_dir.join(format!("{name}.cfg"));
            let const_decl = if has_mv { "CONSTANT mv\n" } else { "" };
            let const_cfg = if has_mv { "CONSTANT mv = mv\n" } else { "" };
            fs::write(
                &tla,
                format!(
                    "\
---- MODULE {name} ----
EXTENDS Integers, FiniteSets
{const_decl}VARIABLE x
Init == x = 0
Next == UNCHANGED x
Inv == {inv}
====
"
                ),
            )
            .unwrap();
            fs::write(
                &cfg,
                format!("{const_cfg}INIT Init\nNEXT Next\nINVARIANT Inv\nCHECK_DEADLOCK FALSE\n"),
            )
            .unwrap();
            let cli_args = args(&["-config", &cfg.to_string_lossy(), &tla.to_string_lossy()]);
            assert_eq!(
                super::run_check_mode(&hir_wrapper, &cli_args),
                expected_rc,
                "{name} HIR"
            );
            assert_eq!(
                super::run_check_mode(&aot_wrapper, &cli_args),
                expected_rc,
                "{name} AOT"
            );
        }

        // Iter 3 Finding 1: VIEW + unenumerable LazySet state values in HIR & AOT.
        {
            let tla = spec_dir.join("F6Iter3ViewInfRec.tla");
            let cfg = spec_dir.join("F6Iter3ViewInfRec.cfg");
            fs::write(
                &tla,
                "\
---- MODULE F6Iter3ViewInfRec ----
EXTENDS Integers
VARIABLE x, y
View == y
Init == x = [a : Nat] /\\ y = 0
Next == y < 2 /\\ y' = y + 1 /\\ UNCHANGED x
Inv == [a |-> 5] \\in x /\\ y <= 2
====
",
            )
            .unwrap();
            fs::write(
                &cfg,
                "VIEW View\nINIT Init\nNEXT Next\nINVARIANT Inv\nCHECK_DEADLOCK FALSE\n",
            )
            .unwrap();
            let cli_args = args(&["-config", &cfg.to_string_lossy(), &tla.to_string_lossy()]);
            assert_eq!(
                super::run_check_mode(&hir_wrapper, &cli_args),
                0,
                "F6Iter3ViewInfRec HIR"
            );
            assert_eq!(
                super::run_check_mode(&aot_wrapper, &cli_args),
                0,
                "F6Iter3ViewInfRec AOT"
            );
        }

        // Iter 3 Finding 4: -dfid 3 underspecified Next -> 75, Seq OOB -> 255 in both HIR & AOT.
        for (name, next_expr, expected_rc) in [
            ("F6Iter3DfidUnderspec", "x' = x + 1", 75),
            ("F6Iter3DfidSeqOob", "x' = <<1>>[99] /\\ y' = y", 255),
        ] {
            let tla = spec_dir.join(format!("{name}.tla"));
            let cfg = spec_dir.join(format!("{name}.cfg"));
            fs::write(
                &tla,
                format!(
                    "\
---- MODULE {name} ----
EXTENDS Integers, Sequences
VARIABLE x, y
Init == x = 0 /\\ y = 0
Next == {next_expr}
====
"
                ),
            )
            .unwrap();
            fs::write(&cfg, "INIT Init\nNEXT Next\nCHECK_DEADLOCK FALSE\n").unwrap();
            let cli_args = args(&[
                "-dfid",
                "3",
                "-config",
                &cfg.to_string_lossy(),
                &tla.to_string_lossy(),
            ]);
            assert_eq!(
                super::run_check_mode(&hir_wrapper, &cli_args),
                expected_rc,
                "{name} HIR"
            );
            assert_eq!(
                super::run_check_mode(&aot_wrapper, &cli_args),
                expected_rc,
                "{name} AOT"
            );
        }

        // Iter 3 Finding 5: -checkpoint 0 + -recover with LazySet state values under VIEW.
        {
            let tla = spec_dir.join("F6Iter3ChkptLazy.tla");
            let cfg = spec_dir.join("F6Iter3ChkptLazy.cfg");
            let meta = spec_dir.join("f6_iter3_chkpt_meta");
            fs::create_dir_all(&meta).unwrap();
            fs::write(
                &tla,
                "\
---- MODULE F6Iter3ChkptLazy ----
EXTENDS Integers
VARIABLE x, y
View == y
Init == x = [a : Nat] /\\ y = 0
Next == y < 2 /\\ y' = y + 1 /\\ UNCHANGED x
Inv == [a |-> 5] \\in x /\\ y <= 2
====
",
            )
            .unwrap();
            fs::write(
                &cfg,
                "VIEW View\nINIT Init\nNEXT Next\nINVARIANT Inv\nCHECK_DEADLOCK FALSE\n",
            )
            .unwrap();
            let chk_args = args(&[
                "-checkpoint",
                "0",
                "-metadir",
                &meta.to_string_lossy(),
                "-config",
                &cfg.to_string_lossy(),
                &tla.to_string_lossy(),
            ]);
            assert_eq!(super::run_check_mode(&hir_wrapper, &chk_args), 0);
            let chk_dir = fs::read_dir(&meta)
                .unwrap()
                .filter_map(Result::ok)
                .map(|e| e.path())
                .find(|p| p.join("vars.chkpt").is_file())
                .expect("vars.chkpt must exist");
            let rec_args = args(&[
                "-recover",
                &chk_dir.to_string_lossy(),
                "-cleanup",
                "-config",
                &cfg.to_string_lossy(),
                &tla.to_string_lossy(),
            ]);
            assert_eq!(super::run_check_mode(&hir_wrapper, &rec_args), 0);
        }

        // Iter 4 Finding 1 & Finding 2: Union concrete-set ordering + error propagation and empty-LHS subseteq.
        for (name, const_cfg, assume_or_inv, is_assume, expected_rc) in [
            (
                "F6Iter4UnionNatStrAss",
                "",
                "5 \\in (Nat \\cup {\"a\"})",
                true,
                10,
            ),
            (
                "F6Iter4UnionStrNatAss",
                "",
                "5 \\in ({\"a\"} \\cup Nat)",
                true,
                10,
            ),
            (
                "F6Iter4UnionStrMatch",
                "",
                "\"a\" \\in (Nat \\cup {\"a\"})",
                true,
                0,
            ),
            (
                "F6Iter4UnionSub1Nat",
                "",
                "5 \\in (SUBSET {1} \\cup Nat)",
                true,
                10,
            ),
            (
                "F6Iter4UnionNatSub1",
                "",
                "5 \\in (Nat \\cup SUBSET {1})",
                true,
                0,
            ),
            (
                "F6Iter4UnionCrossStr",
                "",
                "<<1, 2>> \\in (({1} \\X {2}) \\cup {\"a\"})",
                true,
                10,
            ),
            (
                "F6Iter4UnionRecStr",
                "",
                "[a |-> 1] \\in ([a : {1}] \\cup {\"a\"})",
                true,
                10,
            ),
            (
                "F6Iter4UnionFuncStr",
                "",
                "[z \\in {1} |-> 2] \\in ([{1} -> {2}] \\cup {\"a\"})",
                true,
                10,
            ),
            (
                "F6Iter4UnionSetPredStr",
                "",
                "1 \\in ({z \\in Nat : z < 5} \\cup {\"a\"})",
                true,
                10,
            ),
            (
                "F6Iter4UnionMvSubNat",
                "CONSTANT mv = mv\n",
                "mv \\in (SUBSET Nat \\cup {mv})",
                false,
                0,
            ),
            (
                "F6Iter4UnionNotMvSub1Str",
                "CONSTANT mv = mv\n",
                "~(mv \\in (SUBSET {1} \\cup {\"a\"}))",
                false,
                75,
            ),
            (
                "F6Iter4UnionMv12Str",
                "CONSTANT mv = mv\n",
                "mv \\in ({1, 2} \\cup {\"a\"})",
                false,
                75,
            ),
            ("F6Iter4SubEmptyInSub1", "", "{} \\in SUBSET 1", true, 0),
            ("F6Iter4SubEmptyLe1", "", "{} \\subseteq 1", true, 0),
            (
                "F6Iter4SubSubEmptySub1",
                "",
                "SUBSET {} \\subseteq SUBSET 1",
                true,
                0,
            ),
            (
                "F6Iter4SubSub1Sub1",
                "",
                "SUBSET {1} \\subseteq SUBSET 1",
                true,
                10,
            ),
            (
                "F6Iter4SubEmptyCross1",
                "",
                "({} \\X {1}) \\subseteq 1",
                true,
                0,
            ),
            (
                "F6Iter4SubEmptyDiv0",
                "",
                "{} \\subseteq (1 \\div 0)",
                true,
                10,
            ),
        ] {
            let tla = spec_dir.join(format!("{name}.tla"));
            let cfg = spec_dir.join(format!("{name}.cfg"));
            let const_decl = if const_cfg.is_empty() {
                ""
            } else {
                "CONSTANT mv\n"
            };
            let body = if is_assume {
                format!("ASSUME {assume_or_inv}\nInit == x = 0\nNext == UNCHANGED x\nInv == TRUE\n")
            } else {
                format!("Init == x = 0\nNext == UNCHANGED x\nInv == {assume_or_inv}\n")
            };
            fs::write(
                &tla,
                format!(
                    "\
---- MODULE {name} ----
EXTENDS Integers, Sequences
{const_decl}VARIABLE x
{body}====
"
                ),
            )
            .unwrap();
            fs::write(
                &cfg,
                format!("{const_cfg}INIT Init\nNEXT Next\nINVARIANT Inv\nCHECK_DEADLOCK FALSE\n"),
            )
            .unwrap();
            let cli_args = args(&["-config", &cfg.to_string_lossy(), &tla.to_string_lossy()]);
            assert_eq!(
                super::run_check_mode(&hir_wrapper, &cli_args),
                expected_rc,
                "{name} HIR"
            );
            assert_eq!(
                super::run_check_mode(&aot_wrapper, &cli_args),
                expected_rc,
                "{name} AOT"
            );
        }

        // Iter 5 Findings 1–4 parity across HIR and AOT.
        for (name, assume_or_inv, is_assume, expected_rc) in [
            (
                "F6Iter5NatCrossEmpty",
                "(Nat \\X {}) \\subseteq 1",
                true,
                10,
            ),
            (
                "F6Iter5RecNatEmpty",
                "[a : Nat, b : {}] \\subseteq 1",
                true,
                10,
            ),
            (
                "F6Iter5RecBNatAEmpty",
                "[b : Nat, a : {}] \\subseteq 1",
                true,
                10,
            ),
            ("F6Iter5EmptyCrossNat", "({} \\X Nat) \\subseteq 1", true, 0),
            (
                "F6Iter5RecBEmptyANat",
                "[b : {}, a : Nat] \\subseteq 1",
                true,
                0,
            ),
            (
                "F6Iter5Filter2MFSub1",
                "{y \\in (1..2000000) : y < 0} \\subseteq 1",
                true,
                0,
            ),
            (
                "F6Iter5FilterSub20F",
                "{y \\in SUBSET (1..20) : FALSE} \\in SUBSET 1",
                true,
                0,
            ),
            (
                "F6Iter5DiffSub25",
                "(SUBSET (1..25) \\ SUBSET (1..25)) \\subseteq 1",
                true,
                0,
            ),
            (
                "F6Iter5NatFilterF",
                "{y \\in Nat : FALSE} \\subseteq 1",
                true,
                10,
            ),
            ("F6Iter5CapEmpty1", "({} \\cap 1) = {}", true, 0),
            ("F6Iter5Cap1Empty", "(1 \\cap {}) = {}", true, 0),
            ("F6Iter5DiffEmpty1", "({} \\ 1) = {}", true, 0),
            ("F6Iter5Diff1Empty", "(1 \\ {}) = {}", true, 10),
            ("F6Iter5StrInSeqEmpty", "\"\" \\in Seq({})", true, 0),
            (
                "F6Iter5StrInSeqAB",
                "\"ab\" \\in Seq({\"a\", \"b\"})",
                true,
                0,
            ),
            ("F6Iter5HeadStr", "Head(\"ab\") = \"a\"", true, 0),
            ("F6Iter5TailStr", "Tail(\"ab\") = \"b\"", true, 0),
            (
                "F6Iter5AppendStr",
                "Append(\"ab\", \"c\") = \"abc\"",
                true,
                0,
            ),
            (
                "F6Iter5SelectSeqStr",
                "SelectSeq(\"aba\", LAMBDA c : c = \"a\") = <<\"a\", \"a\">>",
                true,
                0,
            ),
            (
                "F6Iter5StrInSingletonTup",
                "\"a\" \\in {<<\"a\">>}",
                true,
                0,
            ),
            (
                "F6Iter5StrInFilterTup",
                "\"ab\" \\in {<<a, b>> \\in ({\"a\"} \\X {\"b\"}) : a = \"a\"}",
                true,
                0,
            ),
            ("F6Iter5StrEqTupErr", "\"a\" = <<\"a\">>", true, 10),
            ("F6Iter5TupEqStr", "<<\"a\">> = \"a\"", true, 0),
            ("F6Iter5TupInStrSetErr", "<<1>> \\in {\"a\"}", true, 10),
            (
                "F6Iter5LetFuncStr",
                "LET f[<<a, b>> \\in ({\"a\"} \\X {\"b\"})] == a \\o b IN f[\"ab\"] = \"ab\"",
                false,
                0,
            ),
            // Iter 5b Findings 1–2 parity across HIR and AOT.
            (
                "F6Iter5bM1DiffSub25EqEmpty",
                "(SUBSET (1..25) \\ SUBSET (1..25)) = {}",
                true,
                0,
            ),
            (
                "F6Iter5bM2SubDiffSub25Eq",
                "SUBSET (SUBSET (1..25) \\ SUBSET (1..25)) = {{}}",
                true,
                0,
            ),
            (
                "F6Iter5bE10CardDiffSub25",
                "Cardinality(SUBSET (1..25) \\ SUBSET (1..25)) = 0",
                true,
                0,
            ),
            (
                "F6Iter5bDiffSub26Eq",
                "(SUBSET (1..26) \\ SUBSET (1..26)) = {}",
                true,
                0,
            ),
            (
                "F6Iter5bDiffFunc25Card",
                "Cardinality([1..25 -> {1, 2}] \\ [1..25 -> {1, 2}]) = 0",
                true,
                0,
            ),
            (
                "F6Iter5bDiffSub26Sub25Err",
                "(SUBSET (1..26) \\ SUBSET (1..25)) = {}",
                true,
                10,
            ),
            (
                "F6Iter5bM3FinFuncExStrApplyStr",
                "LET f == [<<a, b>> \\in ({\"a\"} \\X {\"b\"}) |-> a \\o b] IN [f EXCEPT ![\"ab\"] = \"xy\"][\"ab\"] = \"xy\"",
                true,
                0,
            ),
            (
                "F6Iter5bM4FinFuncExStrNoopErr",
                "LET f == [<<a, b>> \\in ({\"a\"} \\X {\"b\"}) |-> a \\o b] g == [f EXCEPT ![\"ab\"] = \"xy\"] IN g[<<\"a\", \"b\">>] = \"ab\"",
                true,
                10,
            ),
            (
                "F6Iter5bE14ExceptAtReuseStr",
                "LET f == [<<a, b>> \\in ({\"a\"} \\X {\"b\"}) |-> a \\o b] IN [f EXCEPT ![\"ab\"] = @ \\o \"z\"][\"ab\"] = \"abz\"",
                true,
                0,
            ),
            (
                "F6Iter5bM5LazyInfExTupApplyStr",
                "LET f[<<a, b>> \\in (STRING \\X {\"b\"})] == a \\o b IN [f EXCEPT ![<<\"a\", \"b\">>] = \"xy\"][\"ab\"] = \"xy\"",
                true,
                0,
            ),
            (
                "F6Iter5bE15LazyExceptTupReadErr",
                "LET f[<<a, b>> \\in (STRING \\X {\"b\"})] == a \\o b g == [f EXCEPT ![\"ab\"] = \"xy\"] IN g[<<\"a\", \"b\">>] = \"ab\"",
                true,
                10,
            ),
            (
                "F6Iter5bLazyInfMultiEx2ApplyStr",
                "LET f[a \\in STRING, b \\in {\"b\"}] == a \\o b IN [f EXCEPT ![\"a\", \"b\"] = \"xy\"][\"ab\"] = \"xy\"",
                true,
                0,
            ),
            (
                "F6Iter5bM6FuncTupEqFuncStr",
                "[<<a, b>> \\in ({\"a\"} \\X {\"b\"}) |-> 1] = [s \\in {\"ab\"} |-> 1]",
                true,
                0,
            ),
            (
                "F6Iter5bFuncEqSymStrTupErr",
                "[s \\in {\"ab\"} |-> 1] = [<<a, b>> \\in ({\"a\"} \\X {\"b\"}) |-> 1]",
                true,
                10,
            ),
            (
                "F6Iter5bMultiLevelExcept",
                "LET f == [<<a, b>> \\in ({\"a\"} \\X {\"b\"}) |-> [<<c, d>> \\in ({\"c\"} \\X {\"d\"}) |-> 1]] g == [f EXCEPT ![\"ab\"][\"cd\"] = 99] IN g[\"ab\"][\"cd\"] = 99",
                true,
                0,
            ),
            (
                "F6Iter5cMultiKeyAdv2AndDomPass",
                "LET f == [<<a, b>> \\in ({\"a\", \"c\"} \\X {\"b\"}) |-> a \\o b] g == [f EXCEPT ![\"ab\"] = \"xy\"] g2 == [f EXCEPT ![\"cb\"] = \"zw\"] g3 == [f EXCEPT ![\"ab\"] = \"xy\", ![\"cb\"] = \"zw\"] g4 == [g EXCEPT ![\"zz\"] = \"pq\"] IN (DOMAIN g = {\"ab\", <<\"c\", \"b\">>}) /\\ (DOMAIN g2 = {\"cb\", <<\"a\", \"b\">>}) /\\ (DOMAIN g3 = {\"ab\", \"cb\"}) /\\ (Cardinality(DOMAIN g) = 2) /\\ (\"ab\" \\in DOMAIN g) /\\ (<<\"a\", \"b\">> \\in DOMAIN g) /\\ (\"cb\" \\in DOMAIN g) /\\ (<<\"c\", \"b\">> \\in DOMAIN g) /\\ (g[\"ab\"] = \"xy\") /\\ (g[\"cb\"] = \"cb\") /\\ (g3[\"ab\"] = \"xy\") /\\ (g3[\"cb\"] = \"zw\") /\\ (g4[\"ab\"] = \"xy\") /\\ ({\"ab\", <<\"c\", \"b\">>} = {\"ab\", <<\"c\", \"b\">>}) /\\ (Cardinality({\"ab\", <<\"a\", \"b\">>}) = 1)",
                true,
                0,
            ),
            (
                "F6Iter5cMultiKeyAdv1ApplyErr",
                "LET f == [<<a, b>> \\in ({\"a\", \"c\"} \\X {\"b\"}) |-> a \\o b] g == [f EXCEPT ![\"ab\"] = \"xy\"] IN g[<<\"c\", \"b\">>] = \"cb\"",
                true,
                10,
            ),
            (
                "F6Iter5cMultiKeyAdv1ApplyInvErr",
                "LET f == [<<a, b>> \\in ({\"a\", \"c\"} \\X {\"b\"}) |-> a \\o b] g == [f EXCEPT ![\"ab\"] = \"xy\"] IN g[<<\"c\", \"b\">>] = \"cb\"",
                false,
                75,
            ),
            (
                "F6Iter5cMultiKeyEx2ndApplyErr",
                "LET f == [<<a, b>> \\in ({\"a\", \"c\"} \\X {\"b\"}) |-> a \\o b] g == [f EXCEPT ![\"cb\"] = \"xy\"] IN g[<<\"a\", \"b\">>] = \"ab\"",
                true,
                10,
            ),
            (
                "F6Iter5cMultiKeyFuncSelfEqErr",
                "LET f == [<<a, b>> \\in ({\"a\", \"c\"} \\X {\"b\"}) |-> a \\o b] g == [f EXCEPT ![\"ab\"] = \"xy\"] IN g = g",
                true,
                10,
            ),
            (
                "F6Iter5cMixedSetTupStrErr",
                "LET s == {<<\"c\", \"b\">>, \"ab\"} IN s = s",
                true,
                10,
            ),
            (
                "F6Iter5cMultiExceptStrThenTupErr",
                "LET f == [<<a, b>> \\in ({\"a\", \"c\"} \\X {\"b\"}) |-> a \\o b] g == [f EXCEPT ![\"ab\"] = \"xy\", ![<<\"c\", \"b\">>] = \"zw\"] IN g[\"ab\"] = \"xy\"",
                true,
                10,
            ),
            (
                "F6Iter6UnionSingletonPass",
                "Cardinality({<<\"a\", \"b\">>} \\cup {\"ab\"}) = 1 /\\ (\"a\" \\in {\"a\", 1}) /\\ ({\"a\"} \\subseteq {\"a\", 1}) /\\ (({\"a\"} \\cap {\"a\", 1}) = {\"a\"}) /\\ (\"ab\" \\in {<<a, b>> \\in ({\"a\"} \\X {\"b\"}) : a = \"a\"})",
                true,
                0,
            ),
            (
                "F6Iter6UnionSingletonErr",
                "Cardinality({\"ab\"} \\cup {<<\"a\", \"b\">>}) = 1",
                true,
                10,
            ),
            (
                "F6Iter6UnionSeqCbStrErr",
                "Cardinality({<<\"c\", \"b\">>} \\cup {\"ab\"}) = 2",
                true,
                10,
            ),
            (
                "F6Iter6HeteroCardErr",
                "Cardinality({\"a\", 1}) = 2",
                true,
                10,
            ),
            ("F6Iter6HeteroInOrderErr", "1 \\in {\"a\", 1}", true, 10),
            (
                "F6Iter6TupleForallStrErr",
                "\\A <<a, b>> \\in {\"ab\"} : a = \"a\"",
                true,
                10,
            ),
            (
                "F6Iter6TupleExistsStrErr",
                "\\E <<a, b>> \\in {\"ab\"} : a = \"a\"",
                true,
                10,
            ),
            (
                "F6Iter6TupleFilterStrErr",
                "\"ab\" \\in {<<a, b>> \\in {\"ab\"} : a = \"a\"}",
                true,
                10,
            ),
            (
                "F6Iter6TupleSetMapStrErr",
                "{a \\o b : <<a, b>> \\in {\"ab\"}} = {\"ab\"}",
                true,
                10,
            ),
            (
                "F6Iter6BagsStrTupPass",
                "EXTENDS_BAGS:CopiesIn(\"ab\", SetToBag({\"ab\"}) (+) SetToBag({<<\"a\", \"b\">>})) = 2 /\\ BagIn(<<\"a\", \"b\">>, SetToBag({\"ab\"})) /\\ (SetToBag({<<\"a\", \"b\">>}) \\sqsubseteq SetToBag({\"ab\"}))",
                true,
                0,
            ),
            (
                "F6Iter6BagsStrInTupErr",
                "EXTENDS_BAGS:BagIn(\"ab\", SetToBag({<<\"a\", \"b\">>}))",
                true,
                10,
            ),
            (
                "F6Iter6FuncCombinePass",
                "EXTENDS_TLC:LET f == [s \\in {\"ab\"} |-> 1] g == [<<a, b>> \\in ({\"a\"} \\X {\"b\"}) |-> 2] IN ((f @@ g) = f) /\\ (Cardinality(DOMAIN (f @@ g)) = 1)",
                true,
                0,
            ),
            (
                "F6Iter6FuncCombineMixedErr",
                "EXTENDS_TLC:LET f == [s \\in {\"ab\"} |-> 1] g == [<<a, b>> \\in ({\"a\", \"c\"} \\X {\"b\"}) |-> 2] IN Cardinality(DOMAIN (f @@ g)) = 2",
                true,
                10,
            ),
            (
                "F6Iter6FuncWithRevErr",
                "LET f == [s \\in {\"ab\"} |-> 1] h == [k \\in {<<\"a\", \"b\">>} \\cup DOMAIN f |-> IF k = <<\"a\", \"b\">> THEN 2 ELSE f[k]] IN h[\"ab\"] = 2 /\\ Cardinality(DOMAIN h) = 1",
                true,
                10,
            ),
            (
                "F6Iter6FuncWithoutTupRemStrErr",
                "LET f == [<<a, b>> \\in ({\"a\", \"c\"} \\X {\"b\"}) |-> 1] g == [k \\in DOMAIN f \\ {\"ab\"} |-> f[k]] IN Cardinality(DOMAIN g) = 1",
                true,
                10,
            ),
            (
                "F6Iter6TLCEvalExceptStrErr",
                "EXTENDS_TLC:LET f == [<<a, b>> \\in ({\"a\", \"c\"} \\X {\"b\"}) |-> a \\o b] g == TLCEval([f EXCEPT ![\"ab\"] = \"xy\"]) IN g[\"ab\"] = \"xy\"",
                true,
                10,
            ),
        ] {
            let tla = spec_dir.join(format!("{name}.tla"));
            let cfg = spec_dir.join(format!("{name}.cfg"));
            let (extends_line, expr) =
                if let Some(rest) = assume_or_inv.strip_prefix("EXTENDS_BAGS:") {
                    ("EXTENDS Integers, Sequences, FiniteSets, Bags", rest)
                } else if let Some(rest) = assume_or_inv.strip_prefix("EXTENDS_TLC:") {
                    ("EXTENDS Integers, Sequences, FiniteSets, TLC", rest)
                } else {
                    ("EXTENDS Integers, Sequences, FiniteSets", assume_or_inv)
                };
            let body = if is_assume {
                format!("ASSUME {expr}\nInit == x = 0\nNext == UNCHANGED x\nInv == TRUE\n")
            } else {
                format!("Init == x = 0\nNext == UNCHANGED x\nInv == {expr}\n")
            };
            fs::write(
                &tla,
                format!(
                    "\
---- MODULE {name} ----
{extends_line}
VARIABLE x
{body}====
"
                ),
            )
            .unwrap();
            fs::write(
                &cfg,
                "INIT Init\nNEXT Next\nINVARIANT Inv\nCHECK_DEADLOCK FALSE\n",
            )
            .unwrap();
            let cli_args = args(&["-config", &cfg.to_string_lossy(), &tla.to_string_lossy()]);
            assert_eq!(
                super::run_check_mode(&hir_wrapper, &cli_args),
                expected_rc,
                "{name} HIR"
            );
            assert_eq!(
                super::run_check_mode(&aot_wrapper, &cli_args),
                expected_rc,
                "{name} AOT"
            );
        }

        // Finding 2: Action / State FcnRcdValue EXCEPT !["ab"] exits 75 (TLC parity), while LET FcnLambdaValue succeeds.
        for (name, src, expected_rc) in [
            (
                "F6Iter6ActionMultiBinderExceptErr",
                "\
---- MODULE F6Iter6ActionMultiBinderExceptErr ----
EXTENDS Sequences
VARIABLE f
Init == f = [a \\in {\"a\"}, b \\in {\"b\"} |-> a \\o b]
Next == f' = [f EXCEPT ![\"ab\"] = f[\"ab\"] \\o \"z\"]
Inv == f[\"ab\"] \\in {\"ab\", \"abz\"}
====
",
                75,
            ),
            (
                "F6Iter6LetMultiBinderExceptPass",
                "\
---- MODULE F6Iter6LetMultiBinderExceptPass ----
EXTENDS Sequences
VARIABLE x
Init == x = 0
Next == UNCHANGED x
Inv == LET f == [a \\in {\"a\"}, b \\in {\"b\"} |-> a \\o b] g == [f EXCEPT ![\"ab\"] = \"xy\"] IN g[\"ab\"] = \"xy\"
====
",
                0,
            ),
        ] {
            let tla = spec_dir.join(format!("{name}.tla"));
            let cfg = spec_dir.join(format!("{name}.cfg"));
            fs::write(&tla, src).unwrap();
            fs::write(
                &cfg,
                "INIT Init\nNEXT Next\nINVARIANT Inv\nCHECK_DEADLOCK FALSE\n",
            )
            .unwrap();
            let cli_args = args(&["-config", &cfg.to_string_lossy(), &tla.to_string_lossy()]);
            assert_eq!(
                super::run_check_mode(&hir_wrapper, &cli_args),
                expected_rc,
                "{name} HIR"
            );
            assert_eq!(
                super::run_check_mode(&aot_wrapper, &cli_args),
                expected_rc,
                "{name} AOT"
            );
        }

        // Iter 6b: FuncWithRev / FcnLambdaValue vs constant-op caching & SetEnum norm parity.
        for (name, src, expected_rc) in [
            (
                "F6Iter6bInvLetFuncWithRevErr",
                "\
---- MODULE F6Iter6bInvLetFuncWithRevErr ----
EXTENDS Integers, Sequences, FiniteSets
VARIABLE x
Init == x = 0
Next == UNCHANGED x
Inv == LET f == [s \\in {\"ab\"} |-> 1]
           h == [k \\in {<<\"a\", \"b\">>} \\cup DOMAIN f |-> IF k = <<\"a\", \"b\">> THEN 2 ELSE f[k]]
       IN h[\"ab\"] = 2 /\\ Cardinality(DOMAIN h) = 1
====
",
                75,
            ),
            (
                "F6Iter6bModConstFuncWithRevPass",
                "\
---- MODULE F6Iter6bModConstFuncWithRevPass ----
EXTENDS Integers, Sequences, FiniteSets
VARIABLE x
f == [s \\in {\"ab\"} |-> 1]
h == [k \\in {<<\"a\", \"b\">>} \\cup DOMAIN f |-> IF k = <<\"a\", \"b\">> THEN 2 ELSE f[k]]
Init == x = 0
Next == UNCHANGED x
Inv == h[\"ab\"] = 2 /\\ Cardinality(DOMAIN h) = 1
====
",
                0,
            ),
            (
                "F6Iter6bModConstElseErr",
                "\
---- MODULE F6Iter6bModConstElseErr ----
EXTENDS Integers, Sequences, FiniteSets
VARIABLE x
f == [s \\in {\"ab\"} |-> 1]
h == [k \\in {<<\"a\", \"b\">>} \\cup DOMAIN f |-> IF k = \"zz\" THEN 2 ELSE f[k]]
Init == x = 0
Next == UNCHANGED x
Inv == h[<<\"a\", \"b\">>] = 1
====
",
                75,
            ),
            (
                "F6Iter6bModFInvFuncWithRevErr",
                "\
---- MODULE F6Iter6bModFInvFuncWithRevErr ----
EXTENDS Integers, Sequences, FiniteSets
VARIABLE x
f == [s \\in {\"ab\"} |-> 1]
Init == x = 0
Next == UNCHANGED x
Inv == LET h == [k \\in {<<\"a\", \"b\">>} \\cup DOMAIN f |-> IF k = <<\"a\", \"b\">> THEN 2 ELSE f[k]]
       IN h[\"ab\"] = 2 /\\ Cardinality(DOMAIN h) = 1
====
",
                75,
            ),
            (
                "F6Iter6bParamOpFuncWithRevErr",
                "\
---- MODULE F6Iter6bParamOpFuncWithRevErr ----
EXTENDS Integers, Sequences, FiniteSets
VARIABLE x
f == [s \\in {\"ab\"} |-> 1]
h(u) == [k \\in {<<\"a\", \"b\">>} \\cup DOMAIN f |-> IF k = u THEN 2 ELSE f[k]]
Init == x = 0
Next == UNCHANGED x
Inv == h(<<\"a\", \"b\">>)[\"ab\"] = 2
====
",
                75,
            ),
            (
                "F6Iter6bStateDepFuncWithRevErr",
                "\
---- MODULE F6Iter6bStateDepFuncWithRevErr ----
EXTENDS Integers, Sequences, FiniteSets
VARIABLE x
f == [s \\in {\"ab\"} |-> 1]
h == [k \\in {<<\"a\", \"b\">>} \\cup DOMAIN f |-> IF k = <<\"a\", \"b\">> THEN x + 2 ELSE f[k]]
Init == x = 0
Next == UNCHANGED x
Inv == h[\"ab\"] = 2
====
",
                75,
            ),
            (
                "F6Iter6bFwRevApplyTupElseAssumePass",
                "\
---- MODULE F6Iter6bFwRevApplyTupElseAssumePass ----
EXTENDS Integers, Sequences, FiniteSets
VARIABLE x
ASSUME LET f == [s \\in {\"ab\"} |-> 1]
           h == [k \\in {<<\"a\", \"b\">>} \\cup DOMAIN f |-> IF k = \"zz\" THEN 2 ELSE f[k]]
       IN h[<<\"a\", \"b\">>] = 1
Init == x = 0
Next == UNCHANGED x
Inv == TRUE
====
",
                0,
            ),
            (
                "F6Iter6bFwRevApplyTupElseInvPass",
                "\
---- MODULE F6Iter6bFwRevApplyTupElseInvPass ----
EXTENDS Integers, Sequences, FiniteSets
VARIABLE x
Init == x = 0
Next == UNCHANGED x
Inv == LET f == [s \\in {\"ab\"} |-> 1]
           h == [k \\in {<<\"a\", \"b\">>} \\cup DOMAIN f |-> IF k = \"zz\" THEN 2 ELSE f[k]]
       IN h[<<\"a\", \"b\">>] = 1
====
",
                0,
            ),
            (
                "F6Iter6bElseHAbPass",
                "\
---- MODULE F6Iter6bElseHAbPass ----
EXTENDS Integers, Sequences, FiniteSets
VARIABLE x
ASSUME LET f == [s \\in {\"ab\"} |-> 1]
           h == [k \\in {<<\"a\", \"b\">>} \\cup DOMAIN f |-> IF k = \"zz\" THEN 2 ELSE f[k]]
       IN h[\"ab\"] = 1
Init == x = 0
Next == UNCHANGED x
Inv == TRUE
====
",
                0,
            ),
            (
                "F6Iter6bRevCupHErr",
                "\
---- MODULE F6Iter6bRevCupHErr ----
EXTENDS Integers, Sequences, FiniteSets
VARIABLE x
ASSUME LET f == [s \\in {\"ab\"} |-> 1]
           h == [k \\in DOMAIN f \\cup {<<\"a\", \"b\">>} |-> IF k = \"zz\" THEN 2 ELSE f[k]]
       IN h[\"ab\"] = 1
Init == x = 0
Next == UNCHANGED x
Inv == TRUE
====
",
                10,
            ),
            (
                "F6Iter6bCardFirstPass",
                "\
---- MODULE F6Iter6bCardFirstPass ----
EXTENDS Integers, Sequences, FiniteSets
VARIABLE x
ASSUME LET f == [s \\in {\"ab\"} |-> 1]
           h == [k \\in {<<\"a\", \"b\">>} \\cup DOMAIN f |-> IF k = <<\"a\", \"b\">> THEN 2 ELSE f[k]]
       IN Cardinality(DOMAIN h) = 1 /\\ h[\"ab\"] = 2
Init == x = 0
Next == UNCHANGED x
Inv == TRUE
====
",
                0,
            ),
            (
                "F6Iter6bCardDomFirstElseErr",
                "\
---- MODULE F6Iter6bCardDomFirstElseErr ----
EXTENDS Integers, Sequences, FiniteSets
VARIABLE x
ASSUME LET f == [s \\in {\"ab\"} |-> 1]
           h == [k \\in {<<\"a\", \"b\">>} \\cup DOMAIN f |-> IF k = \"zz\" THEN 2 ELSE f[k]]
       IN Cardinality(DOMAIN h) = 1 /\\ h[<<\"a\", \"b\">>] = 1
Init == x = 0
Next == UNCHANGED x
Inv == TRUE
====
",
                10,
            ),
            (
                "F6Iter6bNormStrTupInPass",
                "\
---- MODULE F6Iter6bNormStrTupInPass ----
EXTENDS Integers, Sequences, FiniteSets
VARIABLE x
ASSUME LET S == {\"ab\"} IN Cardinality(S) = 1 /\\ (<<\"a\", \"b\">> \\in S)
Init == x = 0
Next == UNCHANGED x
Inv == TRUE
====
",
                0,
            ),
            (
                "F6Iter6bNormTupStrInErr",
                "\
---- MODULE F6Iter6bNormTupStrInErr ----
EXTENDS Integers, Sequences, FiniteSets
VARIABLE x
ASSUME LET S == {<<\"a\", \"b\">>} IN Cardinality(S) = 1 /\\ (\"ab\" \\in S)
Init == x = 0
Next == UNCHANGED x
Inv == TRUE
====
",
                10,
            ),
        ] {
            let tla = spec_dir.join(format!("{name}.tla"));
            let cfg = spec_dir.join(format!("{name}.cfg"));
            fs::write(&tla, src).unwrap();
            fs::write(
                &cfg,
                "INIT Init\nNEXT Next\nINVARIANT Inv\nCHECK_DEADLOCK FALSE\n",
            )
            .unwrap();
            let cli_args = args(&["-config", &cfg.to_string_lossy(), &tla.to_string_lossy()]);
            assert_eq!(
                super::run_check_mode(&hir_wrapper, &cli_args),
                expected_rc,
                "{name} HIR"
            );
            assert_eq!(
                super::run_check_mode(&aot_wrapper, &cli_args),
                expected_rc,
                "{name} AOT"
            );
        }
    }

    #[cfg(not(eistla_bazel))]
    #[test]
    #[allow(clippy::too_many_lines)]
    fn f6_iter7_findings_cli_and_aot_parity() {
        use std::fs;
        let manifest_dir = PathBuf::from(env!("CARGO_MANIFEST_DIR"));
        let root = manifest_dir
            .ancestors()
            .nth(2)
            .expect("workspace root")
            .to_path_buf();
        let tmp_guard = super::TempDirGuard::create("eistla_aot_f6_iter7").expect("temp dir");
        let aot_cache = tmp_guard.path().join("cache");
        let spec_dir = tmp_guard.path().join("specs");
        fs::create_dir_all(&spec_dir).unwrap();

        let args =
            |items: &[&str]| -> Vec<String> { items.iter().map(|s| (*s).to_owned()).collect() };
        let hir_wrapper = super::WrapperFlags {
            aot: false,
            no_cache: false,
            cache_dir: None,
            eistla_root: None,
            modules: Vec::new(),
            extern_modules: Vec::new(),
        };
        let aot_wrapper = super::WrapperFlags {
            aot: true,
            no_cache: false,
            cache_dir: Some(aot_cache),
            eistla_root: Some(root),
            modules: Vec::new(),
            extern_modules: Vec::new(),
        };

        // Module dependency for B3_UseThmConst (Finding 3).
        fs::write(
            spec_dir.join("F6Iter7ThmSub.tla"),
            "---- MODULE F6Iter7ThmSub ----\nCONSTANT C\nTHEOREM T == [](C = 0)\n====\n",
        )
        .unwrap();

        let cases: &[(&str, &str, &str, bool, i32)] = &[
            (
                "F6Iter7UnnormState1Then2",
                "---- MODULE F6Iter7UnnormState1Then2 ----\nEXTENDS Integers, Sequences, FiniteSets\nS == {\"ab\"}\nVARIABLE x\nInit == x = 1\nNext == x = 1 /\\ x' = 2\nInv == IF x = 1 THEN (Cardinality(S) = 1) ELSE (<<\"a\", \"b\">> \\in S)\n====\n",
                "INIT Init\nNEXT Next\nINVARIANT Inv\nCHECK_DEADLOCK FALSE\n",
                false,
                0,
            ),
            (
                "F6Iter7UnnormState2Then1",
                "---- MODULE F6Iter7UnnormState2Then1 ----\nEXTENDS Integers, Sequences, FiniteSets\nS == {\"ab\"}\nVARIABLE x\nInit == x = 2\nNext == x = 2 /\\ x' = 1\nInv == IF x = 1 THEN (Cardinality(S) = 1) ELSE (<<\"a\", \"b\">> \\in S)\n====\n",
                "INIT Init\nNEXT Next\nINVARIANT Inv\nCHECK_DEADLOCK FALSE\n",
                false,
                0,
            ),
            (
                "F6Iter7UnnormModConstNestedSet",
                "---- MODULE F6Iter7UnnormModConstNestedSet ----\nEXTENDS Sequences\nT == {{\"ab\"}}\nASSUME \\E s \\in T : <<\"a\", \"b\">> \\in s\nVARIABLE x\nInit == x = 0\nNext == UNCHANGED x\n====\n",
                "INIT Init\nNEXT Next\nCHECK_DEADLOCK FALSE\n",
                false,
                0,
            ),
            (
                "F6Iter7UnnormModConstHetStrFirst",
                "---- MODULE F6Iter7UnnormModConstHetStrFirst ----\nS == {\"a\", 1}\nASSUME \"a\" \\in S\nVARIABLE x\nInit == x = 0\nNext == UNCHANGED x\n====\n",
                "INIT Init\nNEXT Next\nCHECK_DEADLOCK FALSE\n",
                false,
                0,
            ),
            (
                "F6Iter7UnnormModConstHetIntIn",
                "---- MODULE F6Iter7UnnormModConstHetIntIn ----\nS == {\"a\", 1}\nASSUME 1 \\in S\nVARIABLE x\nInit == x = 0\nNext == UNCHANGED x\n====\n",
                "INIT Init\nNEXT Next\nCHECK_DEADLOCK FALSE\n",
                false,
                10,
            ),
            (
                "F6Iter7ActFuncApp",
                "---- MODULE F6Iter7ActFuncApp ----\nEXTENDS Naturals\nVARIABLE x\nInit == x = 0\nNext == LET S == {\"a\"} IN [k \\in (Nat \\cup S) |-> x' = k][5]\nInv == x >= 0\n====\n",
                "INIT Init\nNEXT Next\nINVARIANT Inv\nCHECK_DEADLOCK FALSE\n",
                false,
                75,
            ),
            (
                "F6Iter7PropBoxErr",
                "---- MODULE F6Iter7PropBoxErr ----\nEXTENDS Integers\nVARIABLE x\nInit == x = 0\nNext == UNCHANGED x\nf == [i \\in {1} |-> 1]\nProp == [][f[99] = 1]_x\n====\n",
                "INIT Init\nNEXT Next\nPROPERTY Prop\nCHECK_DEADLOCK FALSE\n",
                false,
                75,
            ),
            (
                "F6Iter7PropBoxDivZero",
                "---- MODULE F6Iter7PropBoxDivZero ----\nEXTENDS Integers\nVARIABLE x\nInit == x = 0\nNext == UNCHANGED x\nProp == [][1 \\div 0 = 1]_x\n====\n",
                "INIT Init\nNEXT Next\nPROPERTY Prop\nCHECK_DEADLOCK FALSE\n",
                false,
                255,
            ),
            (
                "F6Iter7PropBoxHeadEmpty",
                "---- MODULE F6Iter7PropBoxHeadEmpty ----\nEXTENDS Integers, Sequences\nVARIABLE x\nInit == x = 0\nNext == UNCHANGED x\nProp == [][Head(<<>>) = 1]_x\n====\n",
                "INIT Init\nNEXT Next\nPROPERTY Prop\nCHECK_DEADLOCK FALSE\n",
                false,
                255,
            ),
            (
                "F6Iter7PropBoxNonBool42",
                "---- MODULE F6Iter7PropBoxNonBool42 ----\nEXTENDS Integers\nVARIABLE x\nInit == x = 0\nNext == UNCHANGED x\nProp == [][42]_x\n====\n",
                "INIT Init\nNEXT Next\nPROPERTY Prop\nCHECK_DEADLOCK FALSE\n",
                false,
                75,
            ),
            (
                "F6Iter7PropBoxNonBool1",
                "---- MODULE F6Iter7PropBoxNonBool1 ----\nEXTENDS Integers\nVARIABLE x\nInit == x = 0\nNext == UNCHANGED x\nProp == [][1]_x\n====\n",
                "INIT Init\nNEXT Next\nPROPERTY Prop\nCHECK_DEADLOCK FALSE\n",
                false,
                75,
            ),
            (
                "F6Iter7UseThmConst",
                "---- MODULE F6Iter7UseThmConst ----\nVARIABLE x\nInit == x = 0\nNext == UNCHANGED x\nI(k) == INSTANCE F6Iter7ThmSub WITH C <- k\nProp == I(0)!T\n====\n",
                "INIT Init\nNEXT Next\nPROPERTY Prop\nCHECK_DEADLOCK FALSE\n",
                false,
                75,
            ),
            (
                "F6Iter7PropDiamondErr",
                "---- MODULE F6Iter7PropDiamondErr ----\nEXTENDS Integers\nVARIABLE x\nInit == x = 0\nNext == UNCHANGED x\nf == [i \\in {1} |-> 1]\nProp == <>(f[99] = 1)\n====\n",
                "INIT Init\nNEXT Next\nPROPERTY Prop\nCHECK_DEADLOCK FALSE\n",
                false,
                255,
            ),
            (
                "F6Iter7PrintTHetTerse",
                "---- MODULE F6Iter7PrintTHetTerse ----\nEXTENDS Integers, TLC\nASSUME PrintT({\"a\", 1})\nVARIABLE x\nInit == x = 0\nNext == UNCHANGED x\n====\n",
                "INIT Init\nNEXT Next\nCHECK_DEADLOCK FALSE\n",
                true,
                10,
            ),
            (
                "F6Iter7PrintTSubset30Terse",
                "---- MODULE F6Iter7PrintTSubset30Terse ----\nEXTENDS Integers, TLC\nASSUME PrintT(SUBSET (1..30))\nVARIABLE x\nInit == x = 0\nNext == UNCHANGED x\n====\n",
                "INIT Init\nNEXT Next\nCHECK_DEADLOCK FALSE\n",
                true,
                0,
            ),
            (
                "F6Iter7IsFiniteSetPredInf",
                "---- MODULE F6Iter7IsFiniteSetPredInf ----\nEXTENDS Integers, FiniteSets\nASSUME ~IsFiniteSet({x \\in Nat : x < 5})\nVARIABLE y\nInit == y = 0\nNext == UNCHANGED y\n====\n",
                "INIT Init\nNEXT Next\nCHECK_DEADLOCK FALSE\n",
                false,
                10,
            ),
            (
                "F6Iter7SetPredSub30False",
                "---- MODULE F6Iter7SetPredSub30False ----\nEXTENDS Integers\nASSUME ({x \\in SUBSET (1..30) : FALSE}) \\subseteq {1}\nVARIABLE y\nInit == y = 0\nNext == UNCHANGED y\n====\n",
                "INIT Init\nNEXT Next\nCHECK_DEADLOCK FALSE\n",
                false,
                0,
            ),
        ];

        for &(name, src, cfg_src, terse, expected_rc) in cases {
            let tla = spec_dir.join(format!("{name}.tla"));
            let cfg = spec_dir.join(format!("{name}.cfg"));
            fs::write(&tla, src).unwrap();
            fs::write(&cfg, cfg_src).unwrap();
            let cli_args = if terse {
                args(&[
                    "-terse",
                    "-config",
                    &cfg.to_string_lossy(),
                    &tla.to_string_lossy(),
                ])
            } else {
                args(&["-config", &cfg.to_string_lossy(), &tla.to_string_lossy()])
            };
            assert_eq!(
                super::run_check_mode(&hir_wrapper, &cli_args),
                expected_rc,
                "{name} HIR"
            );
            assert_eq!(
                super::run_check_mode(&aot_wrapper, &cli_args),
                expected_rc,
                "{name} AOT"
            );
        }
    }

    #[cfg(not(eistla_bazel))]
    #[test]
    #[allow(clippy::too_many_lines)]
    fn f6_iter8_findings_cli_and_aot_parity() {
        use std::fs;
        let manifest_dir = PathBuf::from(env!("CARGO_MANIFEST_DIR"));
        let root = manifest_dir
            .ancestors()
            .nth(2)
            .expect("workspace root")
            .to_path_buf();
        let tmp_guard = super::TempDirGuard::create("eistla_aot_f6_iter8").expect("temp dir");
        let aot_cache = tmp_guard.path().join("cache");
        let spec_dir = tmp_guard.path().join("specs");
        fs::create_dir_all(&spec_dir).unwrap();

        let args =
            |items: &[&str]| -> Vec<String> { items.iter().map(|s| (*s).to_owned()).collect() };
        let hir_wrapper = super::WrapperFlags {
            aot: false,
            no_cache: false,
            cache_dir: None,
            eistla_root: None,
            modules: Vec::new(),
            extern_modules: Vec::new(),
        };
        let aot_wrapper = super::WrapperFlags {
            aot: true,
            no_cache: false,
            cache_dir: Some(aot_cache),
            eistla_root: Some(root),
            modules: Vec::new(),
            extern_modules: Vec::new(),
        };

        let cases: &[(&str, &str, &str, &[&str], i32)] = &[
            (
                "ProbeA",
                "---- MODULE ProbeA ----\nVARIABLE v\nInit == v = [k \\in {1} |-> \"hello\"]\nNext == v' = v /\\ (\\A b \\in DOMAIN v' : ((v'[b] = 1 /\\ v'[b] = 2) => TRUE))\n====\n",
                "INIT Init\nNEXT Next\n",
                &[],
                75,
            ),
            (
                "ProbeAProp",
                "---- MODULE ProbeAProp ----\nVARIABLE v\nInit == v = [k \\in {1} |-> \"hello\"]\nNext == v' = v\nP == [][\\A b \\in DOMAIN v' : ((v'[b] = 1 /\\ v'[b] = 2) => TRUE)]_v\n====\n",
                "INIT Init\nNEXT Next\nPROPERTY P\n",
                &[],
                75,
            ),
            (
                "ProbeE",
                "---- MODULE ProbeE ----\nVARIABLE x, y\nInit == x = 1 /\\ y = 1\nNext == x' = \"a\" /\\ y' = 1 /\\ (<<x', y'>> = <<x, y>> \\/ TRUE)\n====\n",
                "INIT Init\nNEXT Next\n",
                &[],
                75,
            ),
            (
                "ProbeENeq",
                "---- MODULE ProbeENeq ----\nVARIABLE x, y\nInit == x = 1 /\\ y = 1\nNext == x' = \"a\" /\\ y' = 1 /\\ (<<x', y'>> # <<x, y>>)\n====\n",
                "INIT Init\nNEXT Next\n",
                &[],
                75,
            ),
            (
                "ProbeEProp",
                "---- MODULE ProbeEProp ----\nVARIABLE x, y\nInit == x = 1 /\\ y = 1\nNext == x' = \"a\" /\\ y' = 1\nP == [][<<x, y>> = <<x', y'>> \\/ TRUE]_<<x, y>>\n====\n",
                "INIT Init\nNEXT Next\nPROPERTY P\n",
                &[],
                75,
            ),
            (
                "ProbeA3",
                "---- MODULE ProbeA3 ----\nVARIABLE x\nInit == x = \"hello\"\nNext == x' = x\nP == [][(x' = 1 /\\ x' = 2) => TRUE]_x\n====\n",
                "INIT Init\nNEXT Next\nPROPERTY P\n",
                &[],
                75,
            ),
            (
                "UnchType",
                "---- MODULE UnchType ----\nVARIABLE x\nInit == x = 1\nNext == (x' = \"a\" /\\ UNCHANGED x) \\/ (x' = 1)\n====\n",
                "INIT Init\nNEXT Next\n",
                &[],
                75,
            ),
            (
                "ProbeI3bCont",
                "---- MODULE ProbeI3bCont ----\nEXTENDS Integers\nVARIABLE x\nInit == x = 0\nNext == (x = 0 /\\ x' = 1) \\/ (x = 1 /\\ x' = 2) \\/ (x = 2 /\\ x' = 2)\nInv == x < 2\nLive == <>(x = 99)\n====\n",
                "INIT Init\nNEXT Next\nINVARIANT Inv\nPROPERTY Live\n",
                &["-continue"],
                13,
            ),
            (
                "ProbeI3Cont",
                "---- MODULE ProbeI3Cont ----\nEXTENDS Integers\nVARIABLE x\nInit == x = 0\nNext == (x = 0 /\\ x' = 1) \\/ (x = 1 /\\ x' = 2)\nInv == x < 2\nLive == <>(x = 99)\n====\n",
                "INIT Init\nNEXT Next\nINVARIANT Inv\nPROPERTY Live\n",
                &["-continue"],
                11,
            ),
            (
                "ProbeB2Bfs",
                "---- MODULE ProbeB2Bfs ----\nVARIABLE x\nInit == x = 0\nNext == x' = 1\nP == [][42]_x\n====\n",
                "INIT Init\nNEXT Next\nPROPERTY P\n",
                &[],
                75,
            ),
            (
                "ProbeB2Dfid",
                "---- MODULE ProbeB2Dfid ----\nVARIABLE x\nInit == x = 0\nNext == x' = 1\nP == [][42]_x\n====\n",
                "INIT Init\nNEXT Next\nPROPERTY P\n",
                &["-dfid", "2"],
                13,
            ),
            (
                "ProbeB2Sim",
                "---- MODULE ProbeB2Sim ----\nVARIABLE x\nInit == x = 0\nNext == x' = 1\nP == [][42]_x\n====\n",
                "INIT Init\nNEXT Next\nPROPERTY P\n",
                &["-simulate", "num=3"],
                13,
            ),
        ];

        for &(name, src, cfg_src, extra_flags, expected_rc) in cases {
            let tla = spec_dir.join(format!("{name}.tla"));
            let cfg = spec_dir.join(format!("{name}.cfg"));
            fs::write(&tla, src).unwrap();
            fs::write(&cfg, cfg_src).unwrap();
            let mut cli_vec: Vec<String> = extra_flags.iter().map(|s| (*s).to_owned()).collect();
            cli_vec.extend(args(&[
                "-config",
                &cfg.to_string_lossy(),
                &tla.to_string_lossy(),
            ]));
            assert_eq!(
                super::run_check_mode(&hir_wrapper, &cli_vec),
                expected_rc,
                "{name} HIR"
            );
            assert_eq!(
                super::run_check_mode(&aot_wrapper, &cli_vec),
                expected_rc,
                "{name} AOT"
            );
        }
    }

    #[cfg(not(eistla_bazel))]
    #[test]
    #[allow(clippy::too_many_lines)]
    fn f6_iter8b_unch_box_liveness_cli_and_aot_parity() {
        use std::fs;
        let manifest_dir = PathBuf::from(env!("CARGO_MANIFEST_DIR"));
        let root = manifest_dir
            .ancestors()
            .nth(2)
            .expect("workspace root")
            .to_path_buf();
        let tmp_guard = super::TempDirGuard::create("eistla_aot_f6_iter8b").expect("temp dir");
        let aot_cache = tmp_guard.path().join("cache");
        let spec_dir = tmp_guard.path().join("specs");
        fs::create_dir_all(&spec_dir).unwrap();

        let args =
            |items: &[&str]| -> Vec<String> { items.iter().map(|s| (*s).to_owned()).collect() };
        let hir_wrapper = super::WrapperFlags {
            aot: false,
            no_cache: false,
            cache_dir: None,
            eistla_root: None,
            modules: Vec::new(),
            extern_modules: Vec::new(),
        };
        let aot_wrapper = super::WrapperFlags {
            aot: true,
            no_cache: false,
            cache_dir: Some(aot_cache),
            eistla_root: Some(root),
            modules: Vec::new(),
            extern_modules: Vec::new(),
        };

        let cases: &[(&str, &str, &str, &[&str], i32)] = &[
            (
                "UnchOp",
                "---- MODULE UnchOp ----\nVARIABLE x\nInit == x = 1\nOp == IF x = 1 THEN 1 ELSE \"a\"\nNext == x' = 2 /\\ UNCHANGED Op\n====\n",
                "INIT Init\nNEXT Next\n",
                &[],
                75,
            ),
            (
                "UnchIf",
                "---- MODULE UnchIf ----\nVARIABLE x\nInit == x = 1\nNext == x' = 2 /\\ UNCHANGED (IF x = 1 THEN 1 ELSE \"a\")\n====\n",
                "INIT Init\nNEXT Next\n",
                &[],
                75,
            ),
            (
                "UnchFuncApp",
                "---- MODULE UnchFuncApp ----\nVARIABLE x, f\nInit == x = 1 /\\ f = [k \\in {1} |-> 1]\nNext == x' = 2 /\\ f' = [k \\in {1} |-> \"a\"] /\\ UNCHANGED f[1]\n====\n",
                "INIT Init\nNEXT Next\n",
                &[],
                75,
            ),
            (
                "NegUnch",
                "---- MODULE NegUnch ----\nVARIABLE x\nInit == x = 1\nNext == x' = \"a\" /\\ ~(UNCHANGED x)\n====\n",
                "INIT Init\nNEXT Next\n",
                &[],
                75,
            ),
            (
                "UnchProp",
                "---- MODULE UnchProp ----\nVARIABLE c, x, y\nInit == c = FALSE /\\ x = 1 /\\ y = \"a\"\nNext == c' = TRUE /\\ x' = 1 /\\ y' = \"a\"\nP == [][UNCHANGED (IF c THEN y ELSE x) \\/ TRUE]_<<c, x, y>>\n====\n",
                "INIT Init\nNEXT Next\nPROPERTY P\n",
                &[],
                75,
            ),
            (
                "StrSeqUnch1",
                "---- MODULE StrSeqUnch1 ----\nVARIABLE x\nInit == x = \"ab\"\nNext == x' = <<\"a\", \"b\">> /\\ UNCHANGED x\n====\n",
                "INIT Init\nNEXT Next\n",
                &[],
                75,
            ),
            (
                "StrSeqUnch2",
                "---- MODULE StrSeqUnch2 ----\nVARIABLE x\nInit == x = <<\"a\", \"b\">>\nNext == x' = \"ab\" /\\ UNCHANGED x\n====\n",
                "INIT Init\nNEXT Next\n",
                &[],
                0,
            ),
            (
                "BoxSub",
                "---- MODULE BoxSub ----\nVARIABLE x\nInit == x = 1\nNext == x' = \"a\" \\/ x' = 1\nP == [][FALSE]_x\n====\n",
                "INIT Init\nNEXT Next\nPROPERTY P\n",
                &[],
                75,
            ),
            (
                "BoxUnch",
                "---- MODULE BoxUnch ----\nVARIABLE x\nInit == x = 1\nNext == x' = \"a\" \\/ x' = 1\nP == [][UNCHANGED x]_x\n====\n",
                "INIT Init\nNEXT Next\nPROPERTY P\n",
                &[],
                75,
            ),
            (
                "BoxTrue",
                "---- MODULE BoxTrue ----\nVARIABLE x\nInit == x = 1\nNext == x' = \"a\" \\/ x' = 1\nP == [][TRUE]_x\n====\n",
                "INIT Init\nNEXT Next\nPROPERTY P\n",
                &[],
                0,
            ),
            (
                "BoxStrSeq1",
                "---- MODULE BoxStrSeq1 ----\nVARIABLE x\nInit == x = \"ab\"\nNext == x' = <<\"a\", \"b\">>\nP == [][FALSE]_x\n====\n",
                "INIT Init\nNEXT Next\nPROPERTY P\n",
                &[],
                75,
            ),
            (
                "BoxStrSeq2",
                "---- MODULE BoxStrSeq2 ----\nVARIABLE x\nInit == x = <<\"a\", \"b\">>\nNext == x' = \"ab\"\nP == [][FALSE]_x\n====\n",
                "INIT Init\nNEXT Next\nPROPERTY P\n",
                &[],
                0,
            ),
            (
                "BoxEvAngle1",
                "---- MODULE BoxEvAngle1 ----\nVARIABLE x\nInit == x = 1\nNext == x' = \"a\"\nP == []<><<FALSE>>_x\n====\n",
                "INIT Init\nNEXT Next\nPROPERTY P\n",
                &["-lncheck", "final"],
                255,
            ),
            (
                "NegBoxEvAngle",
                "---- MODULE NegBoxEvAngle ----\nVARIABLE x\nInit == x = 1\nNext == x' = \"a\"\nP == ~([]<><<FALSE>>_x)\n====\n",
                "INIT Init\nNEXT Next\nPROPERTY P\n",
                &["-lncheck", "final"],
                255,
            ),
            (
                "ImpBoxEvAngle",
                "---- MODULE ImpBoxEvAngle ----\nVARIABLE x\nInit == x = 1\nNext == x' = \"a\"\nP == ([]<><<FALSE>>_x) => FALSE\n====\n",
                "INIT Init\nNEXT Next\nPROPERTY P\n",
                &[],
                255,
            ),
            (
                "EvBoxNotFalse",
                "---- MODULE EvBoxNotFalse ----\nVARIABLE x\nInit == x = 2\nNext == x' = \"b\"\nP == <>[][~FALSE]_x\n====\n",
                "INIT Init\nNEXT Next\nPROPERTY P\n",
                &[],
                0,
            ),
            (
                "NotEvBoxNotFalse",
                "---- MODULE NotEvBoxNotFalse ----\nVARIABLE x\nInit == x = 2\nNext == x' = \"b\"\nP == ~(<>[][~FALSE]_x)\n====\n",
                "INIT Init\nNEXT Next\nPROPERTY P\n",
                &[],
                13,
            ),
            (
                "EvBox1",
                "---- MODULE EvBox1 ----\nVARIABLE x\nInit == x = 1\nNext == x' = \"a\" \\/ x' = 1\nP == <>[][TRUE]_x\n====\n",
                "INIT Init\nNEXT Next\nPROPERTY P\n",
                &[],
                0,
            ),
            (
                "WFTemp4",
                "---- MODULE WFTemp4 ----\nVARIABLE x\nInit == x = 1\nNext == x' = \"a\" \\/ x' = 1\nSpec == Init /\\ [][Next]_x /\\ WF_x(Next)\nP == []<>(x = 1)\n====\n",
                "SPECIFICATION Spec\nPROPERTY P\n",
                &[],
                255,
            ),
            (
                "WFClean1",
                "---- MODULE WFClean1 ----\nVARIABLE c, x\nInit == c = FALSE /\\ x = \"ab\"\nNext == c' = TRUE /\\ x' = <<\"a\", \"b\">>\nSpec == Init /\\ [][Next]_<<c, x>> /\\ WF_x(Next)\nP == <>(c = TRUE)\n====\n",
                "SPECIFICATION Spec\nPROPERTY P\n",
                &[],
                255,
            ),
            (
                "WFClean2",
                "---- MODULE WFClean2 ----\nVARIABLE c, x\nInit == c = FALSE /\\ x = <<\"a\", \"b\">>\nNext == c' = TRUE /\\ x' = \"ab\"\nSpec == Init /\\ [][Next]_<<c, x>> /\\ WF_x(Next)\nP == <>(c = TRUE)\n====\n",
                "SPECIFICATION Spec\nPROPERTY P\n",
                &[],
                13,
            ),
        ];

        for &(name, src, cfg_src, extra_flags, expected_rc) in cases {
            let tla = spec_dir.join(format!("{name}.tla"));
            let cfg = spec_dir.join(format!("{name}.cfg"));
            fs::write(&tla, src).unwrap();
            fs::write(&cfg, cfg_src).unwrap();
            let mut cli_vec: Vec<String> = extra_flags.iter().map(|s| (*s).to_owned()).collect();
            cli_vec.extend(args(&[
                "-config",
                &cfg.to_string_lossy(),
                &tla.to_string_lossy(),
            ]));
            assert_eq!(
                super::run_check_mode(&hir_wrapper, &cli_vec),
                expected_rc,
                "{name} HIR"
            );
            assert_eq!(
                super::run_check_mode(&aot_wrapper, &cli_vec),
                expected_rc,
                "{name} AOT"
            );
        }
    }

    #[cfg(not(eistla_bazel))]
    #[test]
    #[allow(clippy::too_many_lines)]
    fn f6_iter9_lncheck_or_short_circuit_and_wf_cli_and_aot_parity() {
        use std::fs;
        let manifest_dir = PathBuf::from(env!("CARGO_MANIFEST_DIR"));
        let root = manifest_dir
            .ancestors()
            .nth(2)
            .expect("workspace root")
            .to_path_buf();
        let tmp_guard = super::TempDirGuard::create("eistla_aot_f6_iter9").expect("temp dir");
        let aot_cache = tmp_guard.path().join("cache");
        let spec_dir = tmp_guard.path().join("specs");
        fs::create_dir_all(&spec_dir).unwrap();

        let args =
            |items: &[&str]| -> Vec<String> { items.iter().map(|s| (*s).to_owned()).collect() };
        let hir_wrapper = super::WrapperFlags {
            aot: false,
            no_cache: false,
            cache_dir: None,
            eistla_root: None,
            modules: Vec::new(),
            extern_modules: Vec::new(),
        };
        let aot_wrapper = super::WrapperFlags {
            aot: true,
            no_cache: false,
            cache_dir: Some(aot_cache),
            eistla_root: Some(root),
            modules: Vec::new(),
            extern_modules: Vec::new(),
        };

        let cases: &[(&str, &str, &str, i32)] = &[
            (
                "InvDepth2VsLive",
                "---- MODULE InvDepth2VsLive ----\nEXTENDS Integers\nVARIABLE x\nInit == x = 0\nNext == (x = 0 /\\ x' = 1) \\/ (x = 1 /\\ x' = 2) \\/ (x = 2 /\\ x' = 2)\nInv == x < 2\nLive == <>(x = 99)\n====\n",
                "INIT Init\nNEXT Next\nINVARIANT Inv\nPROPERTY Live\n",
                12,
            ),
            (
                "LnDefaultVsDeadlock",
                "---- MODULE LnDefaultVsDeadlock ----\nEXTENDS Integers\nVARIABLE x\nInit == x = 0\nNext == x = 0 /\\ x' = 1\nLive == <>(x = 99)\n====\n",
                "INIT Init\nNEXT Next\nPROPERTY Live\n",
                11,
            ),
            (
                "BoxEvAngle_LnDefault",
                "---- MODULE BoxEvAngle_LnDefault ----\nVARIABLE x\nInit == x = 1\nNext == x' = \"a\"\nProp == []<><<FALSE>>_x\n====\n",
                "INIT Init\nNEXT Next\nPROPERTY Prop\n",
                255,
            ),
            (
                "InfLassoCli",
                "---- MODULE InfLassoCli ----\nEXTENDS Integers\nVARIABLES pc, x\nInit == pc = 0 /\\ x = 0\nNext == (pc = 0 /\\ pc' = 1 /\\ x' = 0) \\/ (pc = 1 /\\ pc' = 1 /\\ x' = 0) \\/ (pc = 0 /\\ pc' = 2 /\\ x' = 1) \\/ (pc = 2 /\\ pc' = 2 /\\ x' = x + 1)\nNeverNine == <>(pc = 9)\n====\n",
                "INIT Init\nNEXT Next\nPROPERTY NeverNine\n",
                13,
            ),
            (
                "SC_TrueOr",
                "---- MODULE SC_TrueOr ----\nVARIABLE x\nInit == x = 1\nNext == x' = 1 /\\ (TRUE \\/ x = \"a\")\n====\n",
                "INIT Init\nNEXT Next\n",
                0,
            ),
            (
                "SC_OrBothBound",
                "---- MODULE SC_OrBothBound ----\nVARIABLE x\nInit == x = 1\nNext == x' = 1 /\\ (TRUE \\/ x' = \"a\")\n====\n",
                "INIT Init\nNEXT Next\n",
                0,
            ),
            (
                "SC_OrInInit",
                "---- MODULE SC_OrInInit ----\nVARIABLE x\nInit == x = 1 /\\ (TRUE \\/ x = \"a\")\nNext == x' = 1\n====\n",
                "INIT Init\nNEXT Next\n",
                0,
            ),
            (
                "SC_OrNestedLet",
                "---- MODULE SC_OrNestedLet ----\nVARIABLE x\nInit == x = 1\nNext == x' = 1 /\\ (LET P == TRUE IN P \\/ x = \"a\")\n====\n",
                "INIT Init\nNEXT Next\n",
                0,
            ),
            (
                "SC_OrTwoVarsBound",
                "---- MODULE SC_OrTwoVarsBound ----\nVARIABLE x, y\nInit == x = 1 /\\ y = 1\nNext == x' = 1 /\\ (TRUE \\/ x = \"a\") /\\ y' = 1\n====\n",
                "INIT Init\nNEXT Next\n",
                75,
            ),
            (
                "SC_ExistsIfBad",
                "---- MODULE SC_ExistsIfBad ----\nEXTENDS Integers\nVARIABLE x\nInit == x = 1\nNext == x' = 1 /\\ (\\E y \\in {1, 2} : IF y = 1 THEN TRUE ELSE x = \"a\")\n====\n",
                "INIT Init\nNEXT Next\n",
                0,
            ),
            (
                "WFFalsePlain",
                "---- MODULE WFFalsePlain ----\nVARIABLE x\nInit == x = 1\nNext == x' = \"a\"\nProp == WF_x(FALSE)\n====\n",
                "INIT Init\nNEXT Next\nPROPERTY Prop\n",
                0,
            ),
            (
                "WFFalse",
                "---- MODULE WFFalse ----\nVARIABLE x\nInit == x = 1\nNext == x' = \"a\"\nProp == WF_x(<<FALSE>>_x)\n====\n",
                "INIT Init\nNEXT Next\nPROPERTY Prop\n",
                0,
            ),
            (
                "WFFalseAndPrime",
                "---- MODULE WFFalseAndPrime ----\nVARIABLE x\nInit == x = 1\nNext == x' = \"a\"\nProp == WF_x(FALSE /\\ x' = 2)\n====\n",
                "INIT Init\nNEXT Next\nPROPERTY Prop\n",
                0,
            ),
            (
                "WFPrimeAndFalse",
                "---- MODULE WFPrimeAndFalse ----\nVARIABLE x\nInit == x = 1\nNext == x' = \"a\"\nProp == WF_x(x' = 2 /\\ FALSE)\n====\n",
                "INIT Init\nNEXT Next\nPROPERTY Prop\n",
                0,
            ),
            (
                "WfOneEqTwo",
                "---- MODULE WfOneEqTwo ----\nVARIABLE x\nInit == x = 1\nNext == x' = \"a\"\nProp == WF_x(1 = 2)\n====\n",
                "INIT Init\nNEXT Next\nPROPERTY Prop\n",
                0,
            ),
            (
                "WFVarEqSelf",
                "---- MODULE WFVarEqSelf ----\nVARIABLE x\nInit == x = 1\nNext == x' = \"a\"\nProp == WF_x(x' = x)\n====\n",
                "INIT Init\nNEXT Next\nPROPERTY Prop\n",
                0,
            ),
            (
                "WFCondFalse",
                "---- MODULE WFCondFalse ----\nVARIABLE x\nInit == x = 1\nNext == x' = \"a\"\nProp == WF_x(x = 2 /\\ x' = 3)\n====\n",
                "INIT Init\nNEXT Next\nPROPERTY Prop\n",
                255,
            ),
            (
                "SFFalsePlain",
                "---- MODULE SFFalsePlain ----\nVARIABLE x\nInit == x = 1\nNext == x' = \"a\"\nProp == SF_x(FALSE)\n====\n",
                "INIT Init\nNEXT Next\nPROPERTY Prop\n",
                255,
            ),
        ];

        for &(name, src, cfg_src, expected_rc) in cases {
            let tla = spec_dir.join(format!("{name}.tla"));
            let cfg = spec_dir.join(format!("{name}.cfg"));
            fs::write(&tla, src).unwrap();
            fs::write(&cfg, cfg_src).unwrap();
            let cli_vec = args(&["-config", &cfg.to_string_lossy(), &tla.to_string_lossy()]);
            assert_eq!(
                super::run_check_mode(&hir_wrapper, &cli_vec),
                expected_rc,
                "{name} HIR"
            );
            assert_eq!(
                super::run_check_mode(&aot_wrapper, &cli_vec),
                expected_rc,
                "{name} AOT"
            );
        }
    }

    #[cfg(not(eistla_bazel))]
    #[test]
    #[allow(clippy::too_many_lines)]
    fn f6_iter10_continue_lncheck_empty_func_dump_and_extern_module_cli_and_aot_parity() {
        use std::fs;
        let manifest_dir = PathBuf::from(env!("CARGO_MANIFEST_DIR"));
        let root = manifest_dir
            .ancestors()
            .nth(2)
            .expect("workspace root")
            .to_path_buf();
        let tmp_guard = super::TempDirGuard::create("eistla_aot_f6_iter10").expect("temp dir");
        let aot_cache = tmp_guard.path().join("cache");
        let spec_dir = tmp_guard.path().join("specs");
        let other_dir = tmp_guard.path().join("other_mod");
        fs::create_dir_all(&spec_dir).unwrap();
        fs::create_dir_all(&other_dir).unwrap();

        let args =
            |items: &[&str]| -> Vec<String> { items.iter().map(|s| (*s).to_owned()).collect() };

        // Finding 5: --module + --extern-module across different directories (HIR and --aot)
        let ext_file = other_dir.join("ExtModDiff.tla");
        fs::write(
            &ext_file,
            "---- MODULE ExtModDiff ----\nEXTENDS Naturals\nExtVal == 42\n====\n",
        )
        .unwrap();
        let ext_root_tla = spec_dir.join("RootExtDiff.tla");
        let ext_root_cfg = spec_dir.join("RootExtDiff.cfg");
        fs::write(
            &ext_root_tla,
            "---- MODULE RootExtDiff ----\nEXTENDS ExtModDiff\nVARIABLE x\nInit == x = ExtVal\nNext == x' = x\nInv == x = 42\n====\n",
        )
        .unwrap();
        fs::write(&ext_root_cfg, "INIT Init\nNEXT Next\nINVARIANT Inv\n").unwrap();

        let ext_hir = super::WrapperFlags {
            aot: false,
            no_cache: false,
            cache_dir: None,
            eistla_root: None,
            modules: vec![ext_file.clone()],
            extern_modules: vec!["ExtModDiff".to_owned()],
        };
        let ext_aot = super::WrapperFlags {
            aot: true,
            no_cache: false,
            cache_dir: Some(aot_cache.clone()),
            eistla_root: Some(root.clone()),
            modules: vec![ext_file],
            extern_modules: vec!["ExtModDiff".to_owned()],
        };
        let ext_cli = args(&[
            "-config",
            &ext_root_cfg.to_string_lossy(),
            "-deadlock",
            &ext_root_tla.to_string_lossy(),
        ]);
        assert_eq!(
            super::run_check_mode(&ext_hir, &ext_cli),
            0,
            "ExtModDiff HIR"
        );
        assert_eq!(
            super::run_check_mode(&ext_aot, &ext_cli),
            0,
            "ExtModDiff AOT"
        );

        // Findings 1 & 3: ContinueInfLnDefault + ExcEmptyFuncState/Set + ExcEmptySeqStr
        let hir_wrapper = super::WrapperFlags {
            aot: false,
            no_cache: false,
            cache_dir: None,
            eistla_root: None,
            modules: Vec::new(),
            extern_modules: Vec::new(),
        };
        let aot_wrapper = super::WrapperFlags {
            aot: true,
            no_cache: false,
            cache_dir: Some(aot_cache),
            eistla_root: Some(root),
            modules: Vec::new(),
            extern_modules: Vec::new(),
        };

        let cases: &[(&str, &str, &str, &[&str], i32)] = &[
            (
                "ContinueInfLnDefaultCli",
                "---- MODULE ContinueInfLnDefaultCli ----\nEXTENDS Integers\nVARIABLE x\nInit == x = 0\nNext == x' = x + 1\nInv == x < 3\nLive == <>(x = -1)\n====\n",
                "INIT Init\nNEXT Next\nINVARIANT Inv\nPROPERTY Live\n",
                &["-continue"],
                13,
            ),
            (
                "ExcEmptyFuncStateCli",
                "---- MODULE ExcEmptyFuncStateCli ----\nVARIABLE f\nInit == f = [y \\in {} |-> 0]\nNext == f' = [f EXCEPT ![\"a\"] = 1, !.b = 2, ![1] = 3]\n====\n",
                "INIT Init\nNEXT Next\n",
                &[],
                0,
            ),
            (
                "ExcEmptyFuncSetCli",
                "---- MODULE ExcEmptyFuncSetCli ----\nVARIABLE f\nInit == f \\in [{} -> {1}]\nNext == f' = [f EXCEPT ![\"a\"] = 2]\n====\n",
                "INIT Init\nNEXT Next\n",
                &[],
                0,
            ),
            (
                "ExcEmptySeqStrCli",
                "---- MODULE ExcEmptySeqStrCli ----\nVARIABLE x\nInit == x = [<<>> EXCEPT ![\"a\"] = 1]\nNext == x' = x\n====\n",
                "INIT Init\nNEXT Next\n",
                &[],
                75,
            ),
        ];

        for &(name, src, cfg_src, extra, expected_rc) in cases {
            let tla = spec_dir.join(format!("{name}.tla"));
            let cfg = spec_dir.join(format!("{name}.cfg"));
            fs::write(&tla, src).unwrap();
            fs::write(&cfg, cfg_src).unwrap();
            let mut cli_vec = Vec::with_capacity(extra.len() + 3);
            for &flag in extra {
                cli_vec.push(flag.to_owned());
            }
            cli_vec.push("-config".to_owned());
            cli_vec.push(cfg.to_string_lossy().into_owned());
            cli_vec.push(tla.to_string_lossy().into_owned());
            assert_eq!(
                super::run_check_mode(&hir_wrapper, &cli_vec),
                expected_rc,
                "{name} HIR"
            );
            assert_eq!(
                super::run_check_mode(&aot_wrapper, &cli_vec),
                expected_rc,
                "{name} AOT"
            );
        }
    }

    #[cfg(not(eistla_bazel))]
    #[test]
    #[allow(clippy::too_many_lines)]
    fn f6_iter11_findings_cli_and_aot_parity() {
        use std::fs;
        let manifest_dir = PathBuf::from(env!("CARGO_MANIFEST_DIR"));
        let root = manifest_dir
            .ancestors()
            .nth(2)
            .expect("workspace root")
            .to_path_buf();
        let tmp_guard = super::TempDirGuard::create("eistla_aot_f6_iter11").expect("temp dir");
        let aot_cache = tmp_guard.path().join("cache");
        let spec_dir = tmp_guard.path().join("specs");
        let dir_b = tmp_guard.path().join("dir_b");
        let dir_c = tmp_guard.path().join("dir_c");
        fs::create_dir_all(&spec_dir).unwrap();
        fs::create_dir_all(&dir_b).unwrap();
        fs::create_dir_all(&dir_c).unwrap();

        let args =
            |items: &[&str]| -> Vec<String> { items.iter().map(|s| (*s).to_owned()).collect() };

        // Finding 5: --extern-module with transitive user EXTENDS across 3 directories (HIR and --aot)
        let helper_file = dir_c.join("HelperMod.tla");
        let ext_file = dir_b.join("ExtTrans.tla");
        let ext_root_tla = spec_dir.join("RootTrans.tla");
        let ext_root_cfg = spec_dir.join("RootTrans.cfg");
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
            &ext_root_tla,
            "---- MODULE RootTrans ----\nEXTENDS ExtTrans\nVARIABLE x\nInit == x = ExtVal\nNext == x' = x\nInv == x = 42\n====\n",
        )
        .unwrap();
        fs::write(&ext_root_cfg, "INIT Init\nNEXT Next\nINVARIANT Inv\n").unwrap();

        let ext_hir = super::WrapperFlags {
            aot: false,
            no_cache: false,
            cache_dir: None,
            eistla_root: None,
            modules: vec![helper_file.clone(), ext_file.clone()],
            extern_modules: vec!["ExtTrans".to_owned()],
        };
        let ext_aot = super::WrapperFlags {
            aot: true,
            no_cache: false,
            cache_dir: Some(aot_cache.clone()),
            eistla_root: Some(root.clone()),
            modules: vec![helper_file, ext_file],
            extern_modules: vec!["ExtTrans".to_owned()],
        };
        let ext_cli = args(&[
            "-config",
            &ext_root_cfg.to_string_lossy(),
            "-deadlock",
            &ext_root_tla.to_string_lossy(),
        ]);
        assert_eq!(
            super::run_check_mode(&ext_hir, &ext_cli),
            0,
            "ExternModTransitive HIR"
        );
        assert_eq!(
            super::run_check_mode(&ext_aot, &ext_cli),
            0,
            "ExternModTransitive AOT"
        );

        // Findings 2, 3, 4: ArgMax Reals/Infinity, FuncWithoutEmptyStateVar, StrSetEqEmptyFuncFwd/Rev
        let hir_wrapper = super::WrapperFlags {
            aot: false,
            no_cache: false,
            cache_dir: None,
            eistla_root: None,
            modules: Vec::new(),
            extern_modules: Vec::new(),
        };
        let aot_wrapper = super::WrapperFlags {
            aot: true,
            no_cache: false,
            cache_dir: Some(aot_cache),
            eistla_root: Some(root),
            modules: Vec::new(),
            extern_modules: Vec::new(),
        };

        let cases: &[(&str, &str, &str, i32)] = &[
            (
                "ArgMaxRealsInNextCli",
                "---- MODULE ArgMaxRealsInNextCli ----\nEXTENDS Reals\nVARIABLE x\nInit == x = 0\nNext == x' = CHOOSE a \\in {1 / 2, 1 / 3} : \\A b \\in {1 / 2, 1 / 3} : b <= a\nInv == x \\in {0, 1 / 2}\n====\n",
                "INIT Init\nNEXT Next\nINVARIANT Inv\nCHECK_DEADLOCK FALSE\n",
                0,
            ),
            (
                "ArgMaxInfinityInNextCli",
                "---- MODULE ArgMaxInfinityInNextCli ----\nEXTENDS Reals\nVARIABLE x\nInit == x = 0\nNext == x' = CHOOSE a \\in {1, Infinity} : \\A b \\in {1, Infinity} : b <= a\nInv == x \\in {0, Infinity}\n====\n",
                "INIT Init\nNEXT Next\nINVARIANT Inv\nCHECK_DEADLOCK FALSE\n",
                0,
            ),
            (
                "FuncWithoutEmptyStateVarCli",
                "---- MODULE FuncWithoutEmptyStateVarCli ----\nEXTENDS Integers\nVARIABLE f\nInit == f = <<>>\nNext == f' = [[k \\in DOMAIN f \\ {\"a\"} |-> f[k]] EXCEPT ![\"b\"] = 2]\n====\n",
                "INIT Init\nNEXT Next\nCHECK_DEADLOCK FALSE\n",
                0,
            ),
            (
                "FuncWithoutEmptyStateVarZeroCli",
                "---- MODULE FuncWithoutEmptyStateVarZeroCli ----\nEXTENDS Integers\nVARIABLE f\nInit == f = <<>>\nNext == f' = [[k \\in DOMAIN f \\ {} |-> f[k]] EXCEPT ![\"b\"] = 2]\n====\n",
                "INIT Init\nNEXT Next\nCHECK_DEADLOCK FALSE\n",
                0,
            ),
            (
                "StrSetEqEmptyFuncFwdCli",
                "---- MODULE StrSetEqEmptyFuncFwdCli ----\nVARIABLE x\nInit == x = ({[y \\in {} |-> 0]} = {\"\"})\nNext == x' = x\n====\n",
                "INIT Init\nNEXT Next\nCHECK_DEADLOCK FALSE\n",
                75,
            ),
            (
                "StrSetEqEmptyFuncRevCli",
                "---- MODULE StrSetEqEmptyFuncRevCli ----\nVARIABLE x\nInit == x = ({\"\"} = {[y \\in {} |-> 0]})\nNext == x' = x\n====\n",
                "INIT Init\nNEXT Next\nCHECK_DEADLOCK FALSE\n",
                75,
            ),
            (
                "EmptyFuncEqStrFwdCli",
                "---- MODULE EmptyFuncEqStrFwdCli ----\nVARIABLE x\nInit == x = ([y \\in {} |-> 0] = \"\")\nNext == x' = x\n====\n",
                "INIT Init\nNEXT Next\nCHECK_DEADLOCK FALSE\n",
                75,
            ),
            (
                "EmptyFuncEqStrRevCli",
                "---- MODULE EmptyFuncEqStrRevCli ----\nVARIABLE x\nInit == x = (\"\" = [y \\in {} |-> 0])\nNext == x' = x\n====\n",
                "INIT Init\nNEXT Next\nCHECK_DEADLOCK FALSE\n",
                75,
            ),
        ];

        for &(name, src, cfg_src, expected_rc) in cases {
            let tla = spec_dir.join(format!("{name}.tla"));
            let cfg = spec_dir.join(format!("{name}.cfg"));
            fs::write(&tla, src).unwrap();
            fs::write(&cfg, cfg_src).unwrap();
            let cli_vec = vec![
                "-config".to_owned(),
                cfg.to_string_lossy().into_owned(),
                tla.to_string_lossy().into_owned(),
            ];
            assert_eq!(
                super::run_check_mode(&hir_wrapper, &cli_vec),
                expected_rc,
                "{name} HIR"
            );
            assert_eq!(
                super::run_check_mode(&aot_wrapper, &cli_vec),
                expected_rc,
                "{name} AOT"
            );
        }
    }

    #[cfg(not(eistla_bazel))]
    #[test]
    #[allow(clippy::too_many_lines)]
    fn f6_iter12_findings_cli_and_aot_parity() {
        use std::fs;
        let manifest_dir = PathBuf::from(env!("CARGO_MANIFEST_DIR"));
        let root = manifest_dir
            .ancestors()
            .nth(2)
            .expect("workspace root")
            .to_path_buf();
        let tmp_guard = super::TempDirGuard::create("eistla_aot_f6_iter12").expect("temp dir");
        let aot_cache = tmp_guard.path().join("cache");
        let spec_dir = tmp_guard.path().join("specs");
        let extern_dir = tmp_guard.path().join("ext_mod");
        fs::create_dir_all(&spec_dir).unwrap();
        fs::create_dir_all(&extern_dir).unwrap();

        // Finding 1: ExternRealsRoot (ExtReal EXTENDS Reals, RootNoReal EXTENDS Naturals, ExtReal)
        let ext_file = extern_dir.join("ExtReal.tla");
        let root_tla = spec_dir.join("RootNoReal.tla");
        let root_cfg = spec_dir.join("RootNoReal.cfg");
        fs::write(
            &ext_file,
            "---- MODULE ExtReal ----\nEXTENDS Reals\nHalf == 1 / 2\nInf == Infinity\n====\n",
        )
        .unwrap();
        fs::write(
            &root_tla,
            "---- MODULE RootNoReal ----\nEXTENDS Naturals, ExtReal\nVARIABLE x\nInit == x = 0\nNext == (x = 0 /\\ x' = 1) \\/ (x = 1 /\\ x' = 1)\nInv == (x = 0) \\/ (Half < 1 /\\ 1 < Inf /\\ Half + Half = 1)\n====\n",
        )
        .unwrap();
        fs::write(&root_cfg, "INIT Init\nNEXT Next\nINVARIANT Inv\n").unwrap();

        let ext_hir = super::WrapperFlags {
            aot: false,
            no_cache: false,
            cache_dir: None,
            eistla_root: None,
            modules: vec![ext_file.clone()],
            extern_modules: vec!["ExtReal".to_owned()],
        };
        let ext_aot = super::WrapperFlags {
            aot: true,
            no_cache: false,
            cache_dir: Some(aot_cache.clone()),
            eistla_root: Some(root.clone()),
            modules: vec![ext_file],
            extern_modules: vec!["ExtReal".to_owned()],
        };
        let ext_cli = vec![
            "-deadlock".to_owned(),
            "-workers".to_owned(),
            "1".to_owned(),
            "-config".to_owned(),
            root_cfg.to_string_lossy().into_owned(),
            root_tla.to_string_lossy().into_owned(),
        ];
        assert_eq!(
            super::run_check_mode(&ext_hir, &ext_cli),
            0,
            "ExternRealsRoot HIR"
        );
        assert_eq!(
            super::run_check_mode(&ext_aot, &ext_cli),
            0,
            "ExternRealsRoot AOT"
        );

        // Finding 2: RecLoopKind::SeqConcatAccum with strings, empty strings, empty_func, and mixed-type TypeError (75)
        let hir_wrapper = super::WrapperFlags {
            aot: false,
            no_cache: false,
            cache_dir: None,
            eistla_root: None,
            modules: Vec::new(),
            extern_modules: Vec::new(),
        };
        let aot_wrapper = super::WrapperFlags {
            aot: true,
            no_cache: false,
            cache_dir: Some(aot_cache),
            eistla_root: Some(root),
            modules: Vec::new(),
            extern_modules: Vec::new(),
        };

        let cases: &[(&str, &str, &str, i32)] = &[
            (
                "RecStr1Cli",
                "---- MODULE RecStr1Cli ----\nEXTENDS Naturals, Sequences\nRECURSIVE Rep(_, _)\nRep(s, n) == IF n = 0 THEN \"\" ELSE s \\o Rep(s, n - 1)\nVARIABLE x\nInit == x = 0\nNext == x' = (x + 1) % 2\nInv == Rep(\"a\", x + 1) = IF x = 0 THEN \"a\" ELSE \"aa\"\n====\n",
                "INIT Init\nNEXT Next\nINVARIANT Inv\nCHECK_DEADLOCK FALSE\n",
                0,
            ),
            (
                "RecStr2Cli",
                "---- MODULE RecStr2Cli ----\nEXTENDS Naturals, Sequences\nRECURSIVE Rep2(_)\nRep2(n) == \"b\" \\o (IF n = 0 THEN \"\" ELSE Rep2(n - 1))\nVARIABLE x\nInit == x = 0\nNext == x' = (x + 1) % 2\nInv == Rep2(x) = IF x = 0 THEN \"b\" ELSE \"bb\"\n====\n",
                "INIT Init\nNEXT Next\nINVARIANT Inv\nCHECK_DEADLOCK FALSE\n",
                0,
            ),
            (
                "RecStrEmptyCli",
                "---- MODULE RecStrEmptyCli ----\nEXTENDS Naturals, Sequences\nRECURSIVE RepE1(_), RepE2(_)\nRepE1(n) == IF n = 0 THEN \"\" ELSE \"\" \\o RepE1(n - 1)\nRepE2(n) == \"\" \\o (IF n = 0 THEN \"z\" ELSE RepE2(n - 1))\nVARIABLE x\nInit == x = 0\nNext == x' = (x + 1) % 2\nInv == RepE1(x) = \"\" /\\ RepE2(x) = \"z\"\n====\n",
                "INIT Init\nNEXT Next\nINVARIANT Inv\nCHECK_DEADLOCK FALSE\n",
                0,
            ),
            (
                "RecEmptyFuncSeqCli",
                "---- MODULE RecEmptyFuncSeqCli ----\nEXTENDS Naturals, Sequences\nRECURSIVE SeqA(_), SeqB(_)\nSeqA(n) == IF n = 0 THEN [y \\in {} |-> 0] ELSE <<1>> \\o SeqA(n - 1)\nSeqB(n) == [y \\in {} |-> 0] \\o (IF n = 0 THEN <<2>> ELSE SeqB(n - 1))\nVARIABLE x\nInit == x = 0\nNext == x' = (x + 1) % 2\nInv == SeqA(x) = (IF x = 0 THEN <<>> ELSE <<1>>) /\\ SeqB(x) = <<2>>\n====\n",
                "INIT Init\nNEXT Next\nINVARIANT Inv\nCHECK_DEADLOCK FALSE\n",
                0,
            ),
            (
                "RecMixStrSeqCli",
                "---- MODULE RecMixStrSeqCli ----\nEXTENDS Naturals, Sequences\nRECURSIVE RepMix(_)\nRepMix(n) == IF n = 0 THEN <<1>> ELSE \"a\" \\o RepMix(n - 1)\nVARIABLE x\nInit == x = RepMix(1)\nNext == x' = x\n====\n",
                "INIT Init\nNEXT Next\nCHECK_DEADLOCK FALSE\n",
                75,
            ),
            (
                "RecMixAlwaysStrSeqCli",
                "---- MODULE RecMixAlwaysStrSeqCli ----\nEXTENDS Naturals, Sequences\nRECURSIVE RepMix2(_)\nRepMix2(n) == \"a\" \\o (IF n = 0 THEN <<1>> ELSE RepMix2(n - 1))\nVARIABLE x\nInit == x = RepMix2(0)\nNext == x' = x\n====\n",
                "INIT Init\nNEXT Next\nCHECK_DEADLOCK FALSE\n",
                75,
            ),
            (
                "RecMixEmptySeqStrCli",
                "---- MODULE RecMixEmptySeqStrCli ----\nEXTENDS Naturals, Sequences\nRECURSIVE RepMix3(_)\nRepMix3(n) == IF n = 0 THEN \"a\" ELSE <<>> \\o RepMix3(n - 1)\nVARIABLE x\nInit == x = RepMix3(1)\nNext == x' = x\n====\n",
                "INIT Init\nNEXT Next\nCHECK_DEADLOCK FALSE\n",
                75,
            ),
            (
                "RecMixEmptyStrSeqCli",
                "---- MODULE RecMixEmptyStrSeqCli ----\nEXTENDS Naturals, Sequences\nRECURSIVE RepMix4(_)\nRepMix4(n) == IF n = 0 THEN <<1>> ELSE \"\" \\o RepMix4(n - 1)\nVARIABLE x\nInit == x = RepMix4(1)\nNext == x' = x\n====\n",
                "INIT Init\nNEXT Next\nCHECK_DEADLOCK FALSE\n",
                75,
            ),
            (
                "RecMixAltCli",
                "---- MODULE RecMixAltCli ----\nEXTENDS Naturals, Sequences\nRECURSIVE RepAlt(_)\nRepAlt(n) == IF n = 0 THEN \"c\" ELSE (IF n = 1 THEN <<1>> ELSE \"a\") \\o RepAlt(n - 1)\nVARIABLE x\nInit == x = RepAlt(2)\nNext == x' = x\n====\n",
                "INIT Init\nNEXT Next\nCHECK_DEADLOCK FALSE\n",
                75,
            ),
        ];

        for &(name, src, cfg_src, expected_rc) in cases {
            let tla = spec_dir.join(format!("{name}.tla"));
            let cfg = spec_dir.join(format!("{name}.cfg"));
            fs::write(&tla, src).unwrap();
            fs::write(&cfg, cfg_src).unwrap();
            let cli_vec = vec![
                "-workers".to_owned(),
                "1".to_owned(),
                "-config".to_owned(),
                cfg.to_string_lossy().into_owned(),
                tla.to_string_lossy().into_owned(),
            ];
            assert_eq!(
                super::run_check_mode(&hir_wrapper, &cli_vec),
                expected_rc,
                "{name} HIR"
            );
            assert_eq!(
                super::run_check_mode(&aot_wrapper, &cli_vec),
                expected_rc,
                "{name} AOT"
            );
        }
    }

    #[cfg(not(eistla_bazel))]
    #[test]
    #[allow(clippy::too_many_lines)]
    fn f6_iter13_findings_cli_aot_checkpoint_parity() {
        use std::fs;
        let manifest_dir = PathBuf::from(env!("CARGO_MANIFEST_DIR"));
        let root = manifest_dir
            .ancestors()
            .nth(2)
            .expect("workspace root")
            .to_path_buf();
        let tmp_guard = super::TempDirGuard::create("eistla_aot_f6_iter13").expect("temp dir");
        let aot_cache = tmp_guard.path().join("cache");
        let spec_dir = tmp_guard.path().join("specs");
        fs::create_dir_all(&spec_dir).unwrap();

        let hir_wrapper = super::WrapperFlags {
            aot: false,
            no_cache: false,
            cache_dir: None,
            eistla_root: None,
            modules: Vec::new(),
            extern_modules: Vec::new(),
        };
        let aot_wrapper = super::WrapperFlags {
            aot: true,
            no_cache: false,
            cache_dir: Some(aot_cache),
            eistla_root: Some(root),
            modules: Vec::new(),
            extern_modules: Vec::new(),
        };

        let cases: &[(&str, &str, &str, i32)] = &[
            (
                "BigDomFuncStateCli",
                "---- MODULE BigDomFuncStateCli ----\nEXTENDS Naturals\nVARIABLE x\nInit == x = 0\nNext == x < 1 /\\ x' = x + 1\nInv ==\n  LET F == [s \\in SUBSET (1..25) |-> x]\n      G == [s \\in DOMAIN F |-> x + 1]\n  IN G[{}] = x + 1 /\\ G[{1}] = x + 1\n====\n",
                "INIT Init\nNEXT Next\nINVARIANT Inv\n",
                0,
            ),
            (
                "BigFiltDomFuncStateCli",
                "---- MODULE BigFiltDomFuncStateCli ----\nEXTENDS Naturals\nVARIABLE x\nInit == x = 0\nNext == x < 1 /\\ x' = x + 1\nInv ==\n  LET F == [s \\in SUBSET (1..25) |-> x]\n      G == [s \\in {y \\in DOMAIN F : 1 \\in y} |-> x + 1]\n  IN G[{1}] = x + 1 /\\ ~({} \\in DOMAIN G)\n====\n",
                "INIT Init\nNEXT Next\nINVARIANT Inv\n",
                0,
            ),
            (
                "BigWithoutDomFuncStateCli",
                "---- MODULE BigWithoutDomFuncStateCli ----\nEXTENDS Naturals\nVARIABLE x\nInit == x = 0\nNext == x < 1 /\\ x' = x + 1\nInv ==\n  LET F == [s \\in SUBSET (1..25) |-> x]\n      G == [s \\in (DOMAIN F) \\ {{1}} |-> F[s]]\n  IN G[{}] = x /\\ ~({1} \\in DOMAIN G)\n====\n",
                "INIT Init\nNEXT Next\nINVARIANT Inv\n",
                0,
            ),
            (
                "BigWithDomFuncStateCli",
                "---- MODULE BigWithDomFuncStateCli ----\nEXTENDS Naturals\nVARIABLE x\nInit == x = 0\nNext == x < 1 /\\ x' = x + 1\nInv ==\n  LET F == [s \\in SUBSET (1..25) |-> x]\n      G == [s \\in (DOMAIN F) \\cup {{99}} |-> IF s \\in DOMAIN F THEN F[s] ELSE 77 + x]\n      d == DOMAIN G\n  IN G[{1}] = x /\\ G[{99}] = 77 + x /\\ ({99} \\in d)\n====\n",
                "INIT Init\nNEXT Next\nINVARIANT Inv\n",
                0,
            ),
            (
                "BoxPrimeRandomSubsetCli",
                "---- MODULE BoxPrimeRandomSubsetCli ----\nEXTENDS Integers, Randomization\nVARIABLE x\nInit == x = 0\nNext == x' = x\nProp == [][RandomSubset(-1, {1})' = {}]_x\n====\n",
                "INIT Init\nNEXT Next\nPROPERTY Prop\n",
                75,
            ),
            (
                "NextRandomSubsetNegCli",
                "---- MODULE NextRandomSubsetNegCli ----\nEXTENDS Integers, Randomization\nVARIABLE x\nInit == x = {}\nNext == x' = RandomSubset(-1, {1})\n====\n",
                "INIT Init\nNEXT Next\n",
                75,
            ),
            (
                "InvRandomSubsetNegS2Cli",
                "---- MODULE InvRandomSubsetNegS2Cli ----\nEXTENDS Integers, Randomization\nVARIABLE x\nInit == x = 0\nNext == x = 0 /\\ x' = 1\nInv == x = 0 \\/ RandomSubset(-1, {1}) = {}\n====\n",
                "INIT Init\nNEXT Next\nINVARIANT Inv\n",
                76,
            ),
            (
                "NextRandomSubsetBadTypeCli",
                "---- MODULE NextRandomSubsetBadTypeCli ----\nEXTENDS Integers, Randomization\nVARIABLE x\nInit == x = {}\nNext == x' = RandomSubset(\"bad\", {1})\n====\n",
                "INIT Init\nNEXT Next\n",
                255,
            ),
        ];

        for &(name, src, cfg_src, expected_rc) in cases {
            let tla = spec_dir.join(format!("{name}.tla"));
            let cfg = spec_dir.join(format!("{name}.cfg"));
            fs::write(&tla, src).unwrap();
            fs::write(&cfg, cfg_src).unwrap();
            let cli_vec = vec![
                "-workers".to_owned(),
                "1".to_owned(),
                "-deadlock".to_owned(),
                "-config".to_owned(),
                cfg.to_string_lossy().into_owned(),
                tla.to_string_lossy().into_owned(),
            ];
            assert_eq!(
                super::run_check_mode(&hir_wrapper, &cli_vec),
                expected_rc,
                "{name} HIR"
            );
            assert_eq!(
                super::run_check_mode(&aot_wrapper, &cli_vec),
                expected_rc,
                "{name} AOT"
            );
        }

        // Bug 1B: checkpoint + recover with unpaired UTF-16 surrogates in HIR & AOT.
        let chk_tla = spec_dir.join("SurrChkRecCli.tla");
        let chk_base_cfg = spec_dir.join("SurrChkRecCli_base.cfg");
        let chk_live_cfg = spec_dir.join("SurrChkRecCli_live.cfg");
        fs::write(
            &chk_tla,
            "---- MODULE SurrChkRecCli ----\nEXTENDS Naturals, Sequences\nVARIABLE s, n\nInit == s = Head(\"😀\") /\\ n = 0\nNext == n < 2 /\\ n' = n + 1 /\\ UNCHANGED s\nLiveS == <>(s = Head(\"😀\"))\n====\n",
        )
        .unwrap();
        fs::write(&chk_base_cfg, "INIT Init\nNEXT Next\n").unwrap();
        fs::write(&chk_live_cfg, "INIT Init\nNEXT Next\nPROPERTY LiveS\n").unwrap();

        for (mode_tag, wrapper) in [("HIR", &hir_wrapper), ("AOT", &aot_wrapper)] {
            let meta_dir = tmp_guard.path().join(format!("meta_{mode_tag}"));
            let chk_args = vec![
                "-workers".to_owned(),
                "1".to_owned(),
                "-deadlock".to_owned(),
                "-checkpoint".to_owned(),
                "0".to_owned(),
                "-metadir".to_owned(),
                meta_dir.to_string_lossy().into_owned(),
                "-config".to_owned(),
                chk_base_cfg.to_string_lossy().into_owned(),
                chk_tla.to_string_lossy().into_owned(),
            ];
            assert_eq!(
                super::run_check_mode(wrapper, &chk_args),
                0,
                "SurrChkRecCli checkpoint {mode_tag}"
            );
            let chkpt_subdir = fs::read_dir(&meta_dir)
                .unwrap()
                .filter_map(Result::ok)
                .map(|e| e.path())
                .find(|p| p.join("vars.chkpt").is_file())
                .expect("vars.chkpt subdirectory");
            let rec_args = vec![
                "-workers".to_owned(),
                "1".to_owned(),
                "-deadlock".to_owned(),
                "-recover".to_owned(),
                chkpt_subdir.to_string_lossy().into_owned(),
                "-config".to_owned(),
                chk_live_cfg.to_string_lossy().into_owned(),
                chk_tla.to_string_lossy().into_owned(),
            ];
            assert_eq!(
                super::run_check_mode(wrapper, &rec_args),
                0,
                "SurrChkRecCli recover {mode_tag}"
            );
        }
    }

    #[cfg(not(eistla_bazel))]
    #[test]
    #[allow(clippy::too_many_lines)]
    fn f6_iter14_findings_cli_aot_parity() {
        use std::fs;
        let manifest_dir = PathBuf::from(env!("CARGO_MANIFEST_DIR"));
        let root = manifest_dir
            .ancestors()
            .nth(2)
            .expect("workspace root")
            .to_path_buf();
        let tmp_guard = super::TempDirGuard::create("eistla_aot_f6_iter14").expect("temp dir");
        let aot_cache = tmp_guard.path().join("cache");
        let spec_dir = tmp_guard.path().join("specs");
        fs::create_dir_all(&spec_dir).unwrap();

        let hir_wrapper = super::WrapperFlags {
            aot: false,
            no_cache: false,
            cache_dir: None,
            eistla_root: None,
            modules: Vec::new(),
            extern_modules: Vec::new(),
        };
        let aot_wrapper = super::WrapperFlags {
            aot: true,
            no_cache: false,
            cache_dir: Some(aot_cache),
            eistla_root: Some(root),
            modules: Vec::new(),
            extern_modules: Vec::new(),
        };

        let cases: &[(&str, &str, &str, i32)] = &[
            (
                "FuncSetSubSingCli",
                "---- MODULE FuncSetSubSingCli ----\nEXTENDS Naturals, FiniteSets\nVARIABLE x\nInit == x = 0\nNext == x < 1 /\\ x' = x + 1\nInv ==\n  LET D == SUBSET (1..25)\n      F == [s \\in D |-> x]\n      G == [f \\in [D -> {1}] |-> 1]\n  IN /\\ F \\in [D -> {x}]\n     /\\ ~(F \\in [D -> {x + 1}])\n     /\\ G[[s \\in D |-> 1]] = 1\n     /\\ G = G\n     /\\ [D -> {1}] = {[s \\in D |-> 1]}\n     /\\ {f \\in [D -> {1}] : f[{}] = 1} = {[s \\in D |-> 1]}\n     /\\ [D -> {1}] \\subseteq {[s \\in D |-> 1]}\n     /\\ Cardinality([D -> {1}]) = 1\n     /\\ Cardinality([D -> {}]) = 0\n     /\\ ~(F \\in [D -> {}])\n     /\\ [D -> {}] = {}\n     /\\ [f \\in [D -> {}] |-> 1] = <<>>\n====\n",
                "INIT Init\nNEXT Next\nINVARIANT Inv\n",
                0,
            ),
            (
                "BigRangeSingCli",
                "---- MODULE BigRangeSingCli ----\nEXTENDS Naturals\nVARIABLE x\nInit == x = 0\nNext == x < 1 /\\ x' = x + 1\nInv ==\n  LET D == 1..5000000\n      F == [s \\in D |-> 1]\n      G == [f \\in [D -> {1}] |-> 1]\n  IN F \\in [D -> {1}] /\\ G[F] = 1 /\\ G = G /\\ [D -> {}] = {}\n====\n",
                "INIT Init\nNEXT Next\nINVARIANT Inv\n",
                0,
            ),
            (
                "ExceptSingCli",
                "---- MODULE ExceptSingCli ----\nEXTENDS Naturals\nVARIABLE x\nInit == x = 0\nNext == x < 1 /\\ x' = x + 1\nInv ==\n  LET D == SUBSET (1..25)\n      F1 == [[s \\in D |-> 1] EXCEPT ![{}] = 1]\n      F2 == [[s \\in D |-> 1] EXCEPT ![{}] = 2]\n  IN F1 \\in [D -> {1}] /\\ ~(F2 \\in [D -> {1}])\n====\n",
                "INIT Init\nNEXT Next\nINVARIANT Inv\n",
                0,
            ),
            (
                "SetPredSub26FalseCli",
                "---- MODULE SetPredSub26FalseCli ----\nEXTENDS Naturals\nVARIABLE x\nInit == x = 0\nNext == x < 1 /\\ x' = x + 1\nInv ==\n  /\\ {s \\in SUBSET (1..26) : FALSE} = {}\n  /\\ {y \\in (SUBSET (1..25)) \\cap {{}, {99}} : y = {}} = {{}}\n====\n",
                "INIT Init\nNEXT Next\nINVARIANT Inv\n",
                0,
            ),
            (
                "NatSingRejectCli",
                "---- MODULE NatSingRejectCli ----\nEXTENDS Naturals\nVARIABLE x\nInit == x = 0\nNext == x' = x\nInv == [Nat -> {1}] = {}\n====\n",
                "INIT Init\nNEXT Next\nINVARIANT Inv\n",
                75,
            ),
            (
                "NonSingRejectCli",
                "---- MODULE NonSingRejectCli ----\nEXTENDS Naturals\nVARIABLE x\nInit == x = 0\nNext == x' = x\nInv == [SUBSET (1..25) -> {1, 2}] = {}\n====\n",
                "INIT Init\nNEXT Next\nINVARIANT Inv\n",
                75,
            ),
        ];

        for &(name, src, cfg_src, expected_rc) in cases {
            let tla = spec_dir.join(format!("{name}.tla"));
            let cfg = spec_dir.join(format!("{name}.cfg"));
            fs::write(&tla, src).unwrap();
            fs::write(&cfg, cfg_src).unwrap();
            let cli_vec = vec![
                "-workers".to_owned(),
                "1".to_owned(),
                "-deadlock".to_owned(),
                "-config".to_owned(),
                cfg.to_string_lossy().into_owned(),
                tla.to_string_lossy().into_owned(),
            ];
            assert_eq!(
                super::run_check_mode(&hir_wrapper, &cli_vec),
                expected_rc,
                "{name} HIR"
            );
            assert_eq!(
                super::run_check_mode(&aot_wrapper, &cli_vec),
                expected_rc,
                "{name} AOT"
            );
        }
    }

    #[cfg(not(eistla_bazel))]
    #[test]
    #[allow(clippy::too_many_lines)]
    fn f6_iter15_findings_cli_aot_parity() {
        use std::fs;
        let manifest_dir = PathBuf::from(env!("CARGO_MANIFEST_DIR"));
        let root = manifest_dir
            .ancestors()
            .nth(2)
            .expect("workspace root")
            .to_path_buf();
        let tmp_guard = super::TempDirGuard::create("eistla_aot_f6_iter15").expect("temp dir");
        let aot_cache = tmp_guard.path().join("cache");
        let spec_dir = tmp_guard.path().join("specs");
        fs::create_dir_all(&spec_dir).unwrap();

        let hir_wrapper = super::WrapperFlags {
            aot: false,
            no_cache: false,
            cache_dir: None,
            eistla_root: None,
            modules: Vec::new(),
            extern_modules: Vec::new(),
        };
        let aot_wrapper = super::WrapperFlags {
            aot: true,
            no_cache: false,
            cache_dir: Some(aot_cache),
            eistla_root: Some(root),
            modules: Vec::new(),
            extern_modules: Vec::new(),
        };

        let cases: &[(&str, &str, &str, i32)] = &[
            (
                "FuncSetSetPredDomCodCli",
                "---- MODULE FuncSetSetPredDomCodCli ----\nEXTENDS Naturals, FiniteSets\nVARIABLE x\nInit == x = 0\nNext == x < 1 /\\ x' = x + 1\nInv ==\n  LET D == {n \\in 1..5000000 : n = 1}\n      C == {n \\in 1..5000000 : n <= 2}\n      S == {f \\in [D -> C] : f[1] = 1}\n  IN /\\ Cardinality([D -> {1, 2}]) = 2\n     /\\ Cardinality([D -> C]) = 2\n     /\\ S = {[s \\in {1} |-> 1]}\n     /\\ SUBSET D = {{}, {1}}\n====\n",
                "INIT Init\nNEXT Next\nINVARIANT Inv\n",
                0,
            ),
            (
                "FuncSetSetPredTooBigCli",
                "---- MODULE FuncSetSetPredTooBigCli ----\nEXTENDS Naturals\nVARIABLE x\nInit == x = 0\nNext == x' = x\nInv == [{n \\in 1..5000000 : TRUE} -> {1, 2}] = {}\n====\n",
                "INIT Init\nNEXT Next\nINVARIANT Inv\n",
                75,
            ),
            (
                "MultiBinderBigRangeCli",
                "---- MODULE MultiBinderBigRangeCli ----\nEXTENDS Naturals\nVARIABLE x\nInit == x = 0\nNext == x < 1 /\\ x' = x + 1\nInv ==\n  LET F == [a \\in 1..5000000, b \\in {1} |-> 1]\n      G == [a \\in 1..5000000, <<b, c>> \\in {<<1, 2>>} |-> x + 1]\n      H == [<<a, b>> \\in (1..5000000) \\X {1} |-> 1]\n  IN /\\ F \\in [DOMAIN F -> {1}]\n     /\\ G \\in [DOMAIN G -> {x + 1}]\n     /\\ H \\in [DOMAIN H -> {1}]\n====\n",
                "INIT Init\nNEXT Next\nINVARIANT Inv\n",
                0,
            ),
            (
                "MixedArityTupleFuncErrCli",
                "---- MODULE MixedArityTupleFuncErrCli ----\nEXTENDS Naturals\nVARIABLE x\nInit == x = 0\nNext == x' = x\nInv ==\n  LET F == [<<a, b>> \\in {1, <<1, 2>>} |-> 1]\n  IN F \\in [DOMAIN F -> {1}]\n====\n",
                "INIT Init\nNEXT Next\nINVARIANT Inv\n",
                75,
            ),
            (
                "SetPredUnionEmptyCrossCli",
                "---- MODULE SetPredUnionEmptyCrossCli ----\nEXTENDS Naturals, FiniteSets\nVARIABLE x\nInit == x = 0\nNext == x < 1 /\\ x' = x + 1\nInv ==\n  LET S1 == {s \\in (1..5000000) \\cup ({} \\X Nat) : s = 1}\n      S2 == {s \\in ({} \\X Nat) \\cup (1..3) : s = 1}\n  IN /\\ S1 = {1}\n     /\\ S2 = {1}\n     /\\ S1 = S2\n     /\\ Cardinality(({} \\X Nat) \\cup (1..3)) = 3\n     /\\ ({} \\X Nat) = {}\n====\n",
                "INIT Init\nNEXT Next\nINVARIANT Inv\n",
                0,
            ),
            (
                "EmptyCrossFuncSetAssumeCli",
                "---- MODULE EmptyCrossFuncSetAssumeCli ----\nEXTENDS Naturals\nASSUME ~([s \\in 1..5000000 |-> 1] \\in [1..5000000 -> ({} \\X Nat)])\nVARIABLE x\nInit == x = 0\nNext == x' = x\n====\n",
                "INIT Init\nNEXT Next\n",
                10,
            ),
            (
                "EmptyCrossFuncSetInvCli",
                "---- MODULE EmptyCrossFuncSetInvCli ----\nEXTENDS Naturals\nVARIABLE x\nInit == x = 0\nNext == x' = x\nInv == ~([s \\in 1..5000000 |-> 1] \\in [1..5000000 -> ({} \\X Nat)])\n====\n",
                "INIT Init\nNEXT Next\nINVARIANT Inv\n",
                75,
            ),
            (
                "TupleInEmptyCrossBigCli",
                "---- MODULE TupleInEmptyCrossBigCli ----\nEXTENDS Naturals\nVARIABLE x\nInit == x = 0\nNext == x < 1 /\\ x' = x + 1\nInv == ~([s \\in 1..5000000 |-> <<1, 2>>] \\in [1..5000000 -> ({} \\X Nat)])\n====\n",
                "INIT Init\nNEXT Next\nINVARIANT Inv\n",
                0,
            ),
            (
                "FuncEqSetPredExceptCli",
                "---- MODULE FuncEqSetPredExceptCli ----\nEXTENDS Naturals, FiniteSets, TLC\nVARIABLE x\nInit == x = 0\nNext == x < 1 /\\ x' = x + 1\nInv ==\n  LET D == {n \\in 1..5000000 : n = 1}\n      F1 == [[n \\in D |-> 1] EXCEPT ![1] = 2]\n      F2 == [n \\in D |-> 2]\n  IN /\\ F1 = F2\n     /\\ {F1} = {F2}\n     /\\ Cardinality({F1, F2}) = 1\n     /\\ F1 = (1 :> 2)\n====\n",
                "INIT Init\nNEXT Next\nINVARIANT Inv\n",
                0,
            ),
            (
                "UnionEmptyCrossNonEmptyFuncCli",
                "---- MODULE UnionEmptyCrossNonEmptyFuncCli ----\nEXTENDS Naturals, FiniteSets, TLC\nVARIABLE x\nInit == x = 0\nNext == x < 1 /\\ x' = x + 1\nInv ==\n  LET D == {s \\in (1..5000000) \\cup ({} \\X Nat) : s = 1}\n  IN /\\ [k \\in (({} \\X Nat) \\cup (1..3)) |-> k] = <<1, 2, 3>>\n     /\\ [({} \\X Nat) -> {1, 2}] = {<<>>}\n     /\\ [D -> {1, 2}] = {1 :> 1, 1 :> 2}\n     /\\ SUBSET D = {{}, {1}}\n====\n",
                "INIT Init\nNEXT Next\nINVARIANT Inv\n",
                0,
            ),
            (
                "EmptyCrossFuncSetCardAssumeCli",
                "---- MODULE EmptyCrossFuncSetCardAssumeCli ----\nEXTENDS Naturals, FiniteSets\nASSUME Cardinality([({} \\X Nat) -> {1, 2}]) = 1\nVARIABLE x\nInit == x = 0\nNext == x' = x\n====\n",
                "INIT Init\nNEXT Next\n",
                10,
            ),
        ];

        for &(name, src, cfg_src, expected_rc) in cases {
            let tla = spec_dir.join(format!("{name}.tla"));
            let cfg = spec_dir.join(format!("{name}.cfg"));
            fs::write(&tla, src).unwrap();
            fs::write(&cfg, cfg_src).unwrap();
            let cli_vec = vec![
                "-workers".to_owned(),
                "1".to_owned(),
                "-deadlock".to_owned(),
                "-config".to_owned(),
                cfg.to_string_lossy().into_owned(),
                tla.to_string_lossy().into_owned(),
            ];
            assert_eq!(
                super::run_check_mode(&hir_wrapper, &cli_vec),
                expected_rc,
                "{name} HIR"
            );
            assert_eq!(
                super::run_check_mode(&aot_wrapper, &cli_vec),
                expected_rc,
                "{name} AOT"
            );
        }
    }

    #[cfg(not(eistla_bazel))]
    #[test]
    #[allow(clippy::too_many_lines)]
    fn f6_iter16_findings_cli_aot_parity() {
        use std::fs;
        let manifest_dir = PathBuf::from(env!("CARGO_MANIFEST_DIR"));
        let root = manifest_dir
            .ancestors()
            .nth(2)
            .expect("workspace root")
            .to_path_buf();
        let tmp_guard = super::TempDirGuard::create("eistla_aot_f6_iter16").expect("temp dir");
        let tmp = tmp_guard.path();
        let spec_dir = tmp.join("specs");
        let cache_dir = tmp.join("aot_cache");
        let chk_dir = tmp.join("chkpt_cp2b");
        fs::create_dir_all(&spec_dir).unwrap();
        fs::create_dir_all(&cache_dir).unwrap();
        let hir_wrapper = super::WrapperFlags {
            aot: false,
            no_cache: false,
            cache_dir: None,
            eistla_root: None,
            modules: Vec::new(),
            extern_modules: Vec::new(),
        };
        let aot_wrapper = super::WrapperFlags {
            aot: true,
            no_cache: false,
            cache_dir: Some(cache_dir),
            eistla_root: Some(root),
            modules: Vec::new(),
            extern_modules: Vec::new(),
        };

        let cases: &[(&str, &str, &str, i32)] = &[
            (
                "QStreamBigCli",
                "---- MODULE QStreamBigCli ----\nEXTENDS Naturals, FiniteSets\nVARIABLE x\nInit == x = 0\nNext ==\n  \\/ (x = 0 /\\ \\E <<a, b>> \\in (1..200) \\X (1..200) : a = 1 /\\ b = 2 /\\ x' = a + b)\n  \\/ (x = 3 /\\ x' = 3)\nInv ==\n  /\\ (\\E a \\in 1..5000000, b \\in 1..5000000 : a = 1 /\\ b = 2)\n  /\\ (\\E s \\in SUBSET (1..30) : s = {})\n  /\\ (\\E s \\in SUBSET (1..30) : s = {1})\n  /\\ (\\E r \\in [a : 1..5000000, b : 1..5000000] : r.a = 1 /\\ r.b = 2)\n  /\\ (\\E p \\in (1..5000000) \\X (1..5000000) : p[1] = 1 /\\ p[2] = 2)\n  /\\ (\\E q \\in ((1..2000) \\X (1..2000)) \\X {1} : q[1][1] = 1 /\\ q[1][2] = 2 /\\ q[2] = 1)\n  /\\ (\\E f \\in [1..10 -> 1..10] : f[1] = 1)\n  /\\ ~(\\A s \\in SUBSET (1..30) : s # {})\n  /\\ ~(\\A <<a, b>> \\in (1..5000000) \\X (1..5000000) : a < 0)\n====\n",
                "INIT Init\nNEXT Next\nINVARIANT Inv\n",
                0,
            ),
            (
                "ChooseSub25Cli",
                "---- MODULE ChooseSub25Cli ----\nEXTENDS Naturals\nVARIABLE x\nInit == x = 0\nNext == x < 1 /\\ x' = x + 1\nInv == (CHOOSE s \\in SUBSET (1..25) : s = {}) = {} /\\ (CHOOSE s \\in SUBSET (1..25) : 1 \\in s) = {1}\n====\n",
                "INIT Init\nNEXT Next\nINVARIANT Inv\n",
                0,
            ),
            (
                "ChooseCrossBigErrCli",
                "---- MODULE ChooseCrossBigErrCli ----\nEXTENDS Naturals\nASSUME (CHOOSE <<a, b>> \\in (1..5000000) \\X (1..5000000) : a = 1 /\\ b = 2) = <<1, 2>>\nVARIABLE x\nInit == x = 0\nNext == x' = x\n====\n",
                "INIT Init\nNEXT Next\n",
                10,
            ),
            (
                "CborSetPredSub25Cli",
                "---- MODULE CborSetPredSub25Cli ----\nEXTENDS Naturals, CBOR\nVARIABLE x\nInit == x = 0\nNext == x < 1 /\\ x' = x + 1\nInv == FromCBOR(ToCBOR({s \\in SUBSET (1..25) : s = {} \\/ s = {1}})) = {{}, {1}}\n====\n",
                "INIT Init\nNEXT Next\nINVARIANT Inv\n",
                0,
            ),
            (
                "UnionMultiEmptyCrossCli",
                "---- MODULE UnionMultiEmptyCrossCli ----\nEXTENDS Naturals, FiniteSets\nVARIABLE x\nInit == x = 0\nNext == x < 1 /\\ x' = x + 1\nInv ==\n  /\\ Cardinality(({} \\X Nat) \\cup ({} \\X STRING)) = 0\n  /\\ Cardinality([(({} \\X Nat) \\cup ({} \\X STRING)) -> {1, 2}]) = 1\n  /\\ [n \\in (({} \\X Nat) \\cup ({} \\X STRING)) |-> 1] = <<>>\n  /\\ (({} \\X Nat) \\cup ({} \\X STRING)) = {}\n====\n",
                "INIT Init\nNEXT Next\nINVARIANT Inv\n",
                0,
            ),
            (
                "BagToSetEmptyCrossErrCli",
                "---- MODULE BagToSetEmptyCrossErrCli ----\nEXTENDS Naturals, Bags\nASSUME BagToSet([n \\in ({} \\X Nat) |-> 1]) = {}\nVARIABLE x\nInit == x = 0\nNext == x' = x\n====\n",
                "INIT Init\nNEXT Next\n",
                10,
            ),
            (
                "OversizedLazyFuncVarCli",
                "---- MODULE OversizedLazyFuncVarCli ----\nEXTENDS Naturals\nVARIABLES f, x\nInit == f = [p \\in (1..5000000) \\X {1} |-> 1] /\\ x = 0\nNext == x' = x + 1 /\\ f' = f\nInv == x < 2\n====\n",
                "INIT Init\nNEXT Next\nINVARIANT Inv\n",
                12,
            ),
        ];

        for &(name, src, cfg_src, expected_rc) in cases {
            let tla = spec_dir.join(format!("{name}.tla"));
            let cfg = spec_dir.join(format!("{name}.cfg"));
            fs::write(&tla, src).unwrap();
            fs::write(&cfg, cfg_src).unwrap();
            let cli_vec = vec![
                "-workers".to_owned(),
                "1".to_owned(),
                "-deadlock".to_owned(),
                "-config".to_owned(),
                cfg.to_string_lossy().into_owned(),
                tla.to_string_lossy().into_owned(),
            ];
            assert_eq!(
                super::run_check_mode(&hir_wrapper, &cli_vec),
                expected_rc,
                "{name} HIR"
            );
            assert_eq!(
                super::run_check_mode(&aot_wrapper, &cli_vec),
                expected_rc,
                "{name} AOT"
            );
        }

        // Bug 6 also verified with -checkpoint 1 enabled under both HIR and AOT.
        let cp_tla = spec_dir.join("OversizedLazyFuncVarCli.tla");
        let cp_cfg = spec_dir.join("OversizedLazyFuncVarCli.cfg");
        for (tag, wrapper, sub) in [("HIR", &hir_wrapper, "hir"), ("AOT", &aot_wrapper, "aot")] {
            let dir = chk_dir.join(sub);
            fs::create_dir_all(&dir).unwrap();
            let cli_vec = vec![
                "-workers".to_owned(),
                "1".to_owned(),
                "-deadlock".to_owned(),
                "-checkpoint".to_owned(),
                "1".to_owned(),
                "-metadir".to_owned(),
                dir.to_string_lossy().into_owned(),
                "-config".to_owned(),
                cp_cfg.to_string_lossy().into_owned(),
                cp_tla.to_string_lossy().into_owned(),
            ];
            assert_eq!(
                super::run_check_mode(wrapper, &cli_vec),
                12,
                "OversizedLazyFuncVarCli -checkpoint 1 ({tag})"
            );
        }
    }

    #[cfg(not(eistla_bazel))]
    #[test]
    #[allow(clippy::too_many_lines)]
    fn f6_iter17_findings_cli_aot_parity() {
        use std::fs;
        let manifest_dir = PathBuf::from(env!("CARGO_MANIFEST_DIR"));
        let root = manifest_dir
            .ancestors()
            .nth(2)
            .expect("workspace root")
            .to_path_buf();
        let tmp_guard = super::TempDirGuard::create("eistla_aot_f6_iter17").expect("temp dir");
        let tmp = tmp_guard.path();
        let spec_dir = tmp.join("specs");
        let cache_dir = tmp.join("aot_cache");
        fs::create_dir_all(&spec_dir).unwrap();
        fs::create_dir_all(&cache_dir).unwrap();
        let hir_wrapper = super::WrapperFlags {
            aot: false,
            no_cache: false,
            cache_dir: None,
            eistla_root: None,
            modules: Vec::new(),
            extern_modules: Vec::new(),
        };
        let aot_wrapper = super::WrapperFlags {
            aot: true,
            no_cache: false,
            cache_dir: Some(cache_dir),
            eistla_root: Some(root),
            modules: Vec::new(),
            extern_modules: Vec::new(),
        };

        let cases: &[(&str, &str, &str, i32)] = &[
            (
                "ActForall5MCli",
                "---- MODULE ActForall5MCli ----\nEXTENDS Naturals\nVARIABLE x\nInit == x = 0\nNext == x = 0 /\\ \\A k \\in 1..5000000 : k > 0 /\\ x' = 1\n====\n",
                "INIT Init\nNEXT Next\n",
                0,
            ),
            (
                "ActForall3000Cli",
                "---- MODULE ActForall3000Cli ----\nEXTENDS Naturals\nVARIABLE x\nInit == x = 0\nNext == x = 0 /\\ \\A k \\in 1..3000 : k > 0 /\\ x' = 1\n====\n",
                "INIT Init\nNEXT Next\n",
                0,
            ),
            (
                "InitForall3000Cli",
                "---- MODULE InitForall3000Cli ----\nEXTENDS Naturals\nVARIABLE x\nInit == \\A k \\in 1..3000 : k > 0 /\\ x = 1\nNext == x = 1 /\\ x' = 2\n====\n",
                "INIT Init\nNEXT Next\n",
                0,
            ),
            (
                "LazyFuncSymCli",
                "---- MODULE LazyFuncSymCli ----\nEXTENDS Naturals, TLC\nCONSTANT A\nSym == Permutations(A)\nVARIABLES f, x\nInit == x \\in A /\\ f = [p \\in (1..5000000) \\X {1} |-> x]\nNext == \\E y \\in A : x' = y /\\ f' = [f EXCEPT ![<<1, 1>>] = y]\nLive == []<>(x \\in A)\n====\n",
                "CONSTANT A = {a1, a2}\nSYMMETRY Sym\nINIT Init\nNEXT Next\nPROPERTY Live\n",
                0,
            ),
            (
                "ExistsUnionBigCli",
                "---- MODULE ExistsUnionBigCli ----\nEXTENDS Naturals\nASSUME (\\E s \\in (SUBSET (1..25)) \\cup {{100}} : s = {}) /\\ (\\E p \\in ((1..5000) \\X (1..5000)) \\cup {<<1, 2>>} : p = <<1, 2>>)\nVARIABLE x\nInit == x = 0\nNext == UNCHANGED x\n====\n",
                "INIT Init\nNEXT Next\n",
                0,
            ),
            (
                "BagsLazyBigCli",
                "---- MODULE BagsLazyBigCli ----\nEXTENDS Naturals, Bags\nB == [n \\in (1..5000000) \\X {1} |-> 2]\nASSUME BagIn(<<1, 1>>, B) /\\ CopiesIn(<<1, 1>>, B) = 2 /\\ ~BagIn(<<0, 1>>, B) /\\ CopiesIn(<<0, 1>>, B) = 0\nVARIABLE x\nInit == x = 0\nNext == UNCHANGED x\n====\n",
                "INIT Init\nNEXT Next\n",
                0,
            ),
            (
                "ToJsonObjectEmptyCli",
                "---- MODULE ToJsonObjectEmptyCli ----\nEXTENDS Naturals, Json\nASSUME ToJsonObject({}) = \"{}\"\nVARIABLE x\nInit == x = 0\nNext == UNCHANGED x\n====\n",
                "INIT Init\nNEXT Next\n",
                0,
            ),
        ];

        for &(name, src, cfg_src, expected_rc) in cases {
            let tla = spec_dir.join(format!("{name}.tla"));
            let cfg = spec_dir.join(format!("{name}.cfg"));
            fs::write(&tla, src).unwrap();
            fs::write(&cfg, cfg_src).unwrap();
            let cli_vec = vec![
                "-workers".to_owned(),
                "1".to_owned(),
                "-deadlock".to_owned(),
                "-terse".to_owned(),
                "-config".to_owned(),
                cfg.to_string_lossy().into_owned(),
                tla.to_string_lossy().into_owned(),
            ];
            assert_eq!(
                super::run_check_mode(&hir_wrapper, &cli_vec),
                expected_rc,
                "{name} HIR"
            );
            assert_eq!(
                super::run_check_mode(&aot_wrapper, &cli_vec),
                expected_rc,
                "{name} AOT"
            );
        }
    }

    #[cfg(not(eistla_bazel))]
    #[test]
    #[allow(clippy::too_many_lines)]
    fn f6_iter17b_nonconst_lazy_func_except_cli_aot_parity() {
        use std::fs;
        use std::process::Command;

        let manifest_dir = PathBuf::from(env!("CARGO_MANIFEST_DIR"));
        let root = manifest_dir
            .ancestors()
            .nth(2)
            .expect("workspace root")
            .to_path_buf();
        let tmp_guard = super::TempDirGuard::create("eistla_aot_f6_iter17b").expect("temp dir");
        let tmp = tmp_guard.path();
        let spec_dir = tmp.join("specs");
        let cache_dir = tmp.join("aot_cache");
        fs::create_dir_all(&spec_dir).unwrap();
        fs::create_dir_all(&cache_dir).unwrap();
        let hir_wrapper = super::WrapperFlags {
            aot: false,
            no_cache: false,
            cache_dir: None,
            eistla_root: None,
            modules: Vec::new(),
            extern_modules: Vec::new(),
        };
        let aot_wrapper = super::WrapperFlags {
            aot: true,
            no_cache: false,
            cache_dir: Some(cache_dir.clone()),
            eistla_root: Some(root.clone()),
            modules: Vec::new(),
            extern_modules: Vec::new(),
        };

        let cases: &[(&str, &str, &str, i32, &str)] = &[
            (
                "Adv2dBigCli",
                "---- MODULE Adv2dBigCli ----\nEXTENDS Naturals\nVARIABLES f, x\nInit == x = 1 /\\ f = [p \\in (1..5000000) \\X {1, 2} |-> IF p[1] = 1 THEN p[2] ELSE x]\nNext == x' = 1 /\\ f' = [f EXCEPT ![<<1, 1>>] = 1]\n====\n",
                "INIT Init\nNEXT Next\n",
                0,
                "1 distinct states found",
            ),
            (
                "Adv2eBigCli",
                "---- MODULE Adv2eBigCli ----\nEXTENDS Naturals\nVARIABLES f, x\nInit == x = 1 /\\ f = [p \\in (1..5000000) \\X {1, 2} |-> IF p[1] = 1 THEN p[2] ELSE x]\nNext == x' = 2 /\\ (f' = [[f EXCEPT ![<<1, 1>>] = 2] EXCEPT ![<<1, 2>>] = 1] \\/ f' = [[f EXCEPT ![<<1, 2>>] = 1] EXCEPT ![<<1, 1>>] = 2])\n====\n",
                "INIT Init\nNEXT Next\n",
                0,
                "2 distinct states found",
            ),
            (
                "Adv2aBigCli",
                "---- MODULE Adv2aBigCli ----\nEXTENDS Naturals, TLC\nCONSTANT A\nSym == Permutations(A)\nVARIABLES f, x\nInit == x \\in A /\\ f = [p \\in (1..5000000) \\X A |-> IF p[1] = 1 THEN p[2] ELSE x]\nNext == \\E y \\in A, z \\in A, w \\in A : x' = y /\\ f' = [f EXCEPT ![<<1, z>>] = w]\n====\n",
                "CONSTANT A = {a1, a2}\nSYMMETRY Sym\nINIT Init\nNEXT Next\n",
                0,
                "8 distinct states found",
            ),
            (
                "Adv2cBigCli",
                "---- MODULE Adv2cBigCli ----\nEXTENDS Naturals, TLC\nCONSTANT A\nSym == Permutations(A)\nVARIABLES f, x\nInit == x \\in A /\\ f = [p \\in (1..5000000) \\X A |-> IF p[1] = 1 THEN p[2] ELSE x]\nNext == \\E y \\in A, z \\in A : x' = y /\\ f' = [[f EXCEPT ![<<1, z>>] = y] EXCEPT ![<<1, y>>] = z]\n====\n",
                "CONSTANT A = {a1, a2}\nSYMMETRY Sym\nINIT Init\nNEXT Next\n",
                0,
                "6 distinct states found",
            ),
        ];

        for &(name, src, cfg_src, expected_rc, expected_dist_txt) in cases {
            let tla = spec_dir.join(format!("{name}.tla"));
            let cfg = spec_dir.join(format!("{name}.cfg"));
            fs::write(&tla, src).unwrap();
            fs::write(&cfg, cfg_src).unwrap();
            let cli_vec = vec![
                "-workers".to_owned(),
                "1".to_owned(),
                "-deadlock".to_owned(),
                "-config".to_owned(),
                cfg.to_string_lossy().into_owned(),
                tla.to_string_lossy().into_owned(),
            ];
            assert_eq!(
                super::run_check_mode(&hir_wrapper, &cli_vec),
                expected_rc,
                "{name} HIR"
            );
            assert_eq!(
                super::run_check_mode(&aot_wrapper, &cli_vec),
                expected_rc,
                "{name} AOT"
            );
            let bin = super::ensure_aot_binary(
                &spec_dir,
                name,
                &[],
                Some(&cache_dir),
                Some(&root),
                false,
            )
            .unwrap_or_else(|e| panic!("ensure_aot_binary({name}) failed: {}", e.into_message()));
            let out = Command::new(&bin)
                .args([
                    "-workers",
                    "1",
                    "-deadlock",
                    "-config",
                    &cfg.to_string_lossy(),
                    &tla.to_string_lossy(),
                ])
                .output()
                .unwrap();
            assert_eq!(out.status.code(), Some(expected_rc), "{name} bin exit");
            let stdout = String::from_utf8_lossy(&out.stdout);
            assert!(
                stdout.contains(expected_dist_txt),
                "{name} expected `{expected_dist_txt}` in AOT stdout, got:\n{stdout}"
            );
        }
    }

    #[cfg(not(eistla_bazel))]
    #[test]
    #[allow(clippy::too_many_lines)]
    fn f6_iter17c_sym3_bounded_big_cli_aot_parity() {
        use std::fs;
        use std::process::Command;

        let manifest_dir = PathBuf::from(env!("CARGO_MANIFEST_DIR"));
        let root = manifest_dir
            .ancestors()
            .nth(2)
            .expect("workspace root")
            .to_path_buf();
        let tmp_guard = super::TempDirGuard::create("eistla_aot_f6_iter17c").expect("temp dir");
        let tmp = tmp_guard.path();
        let spec_dir = tmp.join("specs");
        let cache_dir = tmp.join("aot_cache");
        fs::create_dir_all(&spec_dir).unwrap();
        fs::create_dir_all(&cache_dir).unwrap();
        let hir_wrapper = super::WrapperFlags {
            aot: false,
            no_cache: false,
            cache_dir: None,
            eistla_root: None,
            modules: Vec::new(),
            extern_modules: Vec::new(),
        };
        let aot_wrapper = super::WrapperFlags {
            aot: true,
            no_cache: false,
            cache_dir: Some(cache_dir.clone()),
            eistla_root: Some(root.clone()),
            modules: Vec::new(),
            extern_modules: Vec::new(),
        };

        let cases: &[(&str, &str, &str, &str)] = &[
            (
                "Iter17cSym3BoundedSmallCli",
                "---- MODULE Iter17cSym3BoundedSmallCli ----\nEXTENDS Naturals, TLC\nCONSTANT S\nSym == Permutations(S)\nDom == (1..3) \\X (S \\X {1, 2})\nVARIABLES f, x\nInit == x \\in S /\\ f = [p \\in Dom |-> IF p[1] = 1 THEN p[2][1] ELSE x]\nNext == \\E y \\in S : x' = y /\\ f' = [f EXCEPT ![<<1, <<x, 1>>>>] = f[<<1, <<x, 2>>>>], ![<<1, <<x, 2>>>>] = y]\n====\n",
                "CONSTANT S = {m1, m2, m3}\nSYMMETRY Sym\nINIT Init\nNEXT Next\n",
                "1152 states generated, 383 distinct states found",
            ),
            (
                "Iter17cSym3BoundedBigCli",
                "---- MODULE Iter17cSym3BoundedBigCli ----\nEXTENDS Naturals, TLC\nCONSTANT S\nSym == Permutations(S)\nDom == (1..5000000) \\X (S \\X {1, 2})\nVARIABLES f, x\nInit == x \\in S /\\ f = [p \\in Dom |-> IF p[1] = 1 THEN p[2][1] ELSE x]\nNext == \\E y \\in S : x' = y /\\ f' = [f EXCEPT ![<<1, <<x, 1>>>>] = f[<<1, <<x, 2>>>>], ![<<1, <<x, 2>>>>] = y]\n====\n",
                "CONSTANT S = {m1, m2, m3}\nSYMMETRY Sym\nINIT Init\nNEXT Next\n",
                "1152 states generated, 383 distinct states found",
            ),
        ];

        for &(name, src, cfg_src, expected_txt) in cases {
            let tla = spec_dir.join(format!("{name}.tla"));
            let cfg = spec_dir.join(format!("{name}.cfg"));
            fs::write(&tla, src).unwrap();
            fs::write(&cfg, cfg_src).unwrap();
            let cli_vec = vec![
                "-workers".to_owned(),
                "1".to_owned(),
                "-deadlock".to_owned(),
                "-config".to_owned(),
                cfg.to_string_lossy().into_owned(),
                tla.to_string_lossy().into_owned(),
            ];
            assert_eq!(
                super::run_check_mode(&hir_wrapper, &cli_vec),
                0,
                "{name} HIR"
            );
            assert_eq!(
                super::run_check_mode(&aot_wrapper, &cli_vec),
                0,
                "{name} AOT"
            );
            let bin = super::ensure_aot_binary(
                &spec_dir,
                name,
                &[],
                Some(&cache_dir),
                Some(&root),
                false,
            )
            .unwrap_or_else(|e| panic!("ensure_aot_binary({name}) failed: {}", e.into_message()));
            let out = Command::new(&bin)
                .args([
                    "-workers",
                    "1",
                    "-deadlock",
                    "-config",
                    &cfg.to_string_lossy(),
                    &tla.to_string_lossy(),
                ])
                .output()
                .unwrap();
            assert_eq!(out.status.code(), Some(0), "{name} bin exit");
            let stdout = String::from_utf8_lossy(&out.stdout);
            assert!(
                stdout.contains(expected_txt),
                "{name} expected `{expected_txt}` in AOT stdout, got:\n{stdout}"
            );
        }
    }

    #[cfg(not(eistla_bazel))]
    #[test]
    #[allow(clippy::too_many_lines)]
    fn f6_iter17d_gate17c_remediation_cli_aot_parity() {
        use std::fs;
        use std::process::Command;
        let manifest_dir = PathBuf::from(env!("CARGO_MANIFEST_DIR"));
        let root = manifest_dir
            .ancestors()
            .nth(2)
            .expect("workspace root")
            .to_path_buf();
        let tmp_guard = super::TempDirGuard::create("eistla_aot_f6_iter17d").expect("temp dir");
        let tmp = tmp_guard.path();
        let spec_dir = tmp.join("specs");
        let cache_dir = tmp.join("aot_cache");
        fs::create_dir_all(&spec_dir).unwrap();
        fs::create_dir_all(&cache_dir).unwrap();
        let hir_wrapper = super::WrapperFlags {
            aot: false,
            no_cache: false,
            cache_dir: None,
            eistla_root: None,
            modules: Vec::new(),
            extern_modules: Vec::new(),
        };
        let aot_wrapper = super::WrapperFlags {
            aot: true,
            no_cache: false,
            cache_dir: Some(cache_dir.clone()),
            eistla_root: Some(root.clone()),
            modules: Vec::new(),
            extern_modules: Vec::new(),
        };

        let cases: &[(&str, &str, &str, &str)] = &[
            (
                "Iter17dSetPredCapSymSmallCli",
                "---- MODULE Iter17dSetPredCapSymSmallCli ----\nEXTENDS Naturals, TLC\nCONSTANT S\nSym == Permutations(S)\nVARIABLES x, y, sp, f\nReadX(v) == x = v\nSp == {p \\in (1..3) \\X S : ReadX(p[2]) /\\ p[1] = 1}\nFn(v) == [p \\in (1..3) \\X S |-> IF p[1] = 1 THEN v ELSE p[2]]\nInit == x \\in S /\\ y \\in S /\\ sp = Sp /\\ f = Fn(x)\nNext == \\E nx \\in S, ny \\in S : x' = nx /\\ y' = ny /\\ sp' = Sp /\\ f' = Fn(x)\n====\n",
                "CONSTANT S = {m1, m2, m3}\nSYMMETRY Sym\nINIT Init\nNEXT Next\n",
                "54 states generated, 5 distinct states found",
            ),
            (
                "Iter17dSetPredCapSymBigCli",
                "---- MODULE Iter17dSetPredCapSymBigCli ----\nEXTENDS Naturals, TLC\nCONSTANT S\nSym == Permutations(S)\nVARIABLES x, y, sp, f\nReadX(v) == x = v\nSp == {p \\in (1..5000000) \\X S : ReadX(p[2]) /\\ p[1] = 1}\nFn(v) == [p \\in (1..5000000) \\X S |-> IF p[1] = 1 THEN v ELSE p[2]]\nInit == x \\in S /\\ y \\in S /\\ sp = Sp /\\ f = Fn(x)\nNext == \\E nx \\in S, ny \\in S : x' = nx /\\ y' = ny /\\ sp' = Sp /\\ f' = Fn(x)\n====\n",
                "CONSTANT S = {m1, m2, m3}\nSYMMETRY Sym\nINIT Init\nNEXT Next\n",
                "54 states generated, 5 distinct states found",
            ),
            (
                "Iter17dAdv2aBigMixedNoStepCli",
                "---- MODULE Iter17dAdv2aBigMixedNoStepCli ----\nEXTENDS Naturals, TLC\nCONSTANT S\nSym == Permutations(S)\nVARIABLES k, x, f\nInit == k \\in {1, 2, 3} /\\ x \\in S /\\ f = [n \\in 1..5000000 |-> IF n = 1 THEN x ELSE k]\nNext == k' = k /\\ FALSE\n====\n",
                "CONSTANT S = {m1, m2, m3}\nSYMMETRY Sym\nINIT Init\nNEXT Next\n",
                "9 states generated, 3 distinct states found",
            ),
            (
                "Iter17dUnenumSetPredWireBigCli",
                "---- MODULE Iter17dUnenumSetPredWireBigCli ----\nEXTENDS Naturals, TLC\nCONSTANT S\nSym == Permutations(S)\nDom == {q \\in (1..5000000) \\X S : q[1] <= 2}\nVARIABLES x, f\nInit == x \\in S /\\ f = [q \\in Dom |-> IF q[2] = x THEN 1 ELSE 0]\nNext == \\E y \\in S : x' = y /\\ f' = [f EXCEPT ![<<1, y>>] = 2]\n====\n",
                "CONSTANT S = {m1, m2, m3}\nSYMMETRY Sym\nINIT Init\nNEXT Next\n",
                "27 states generated, 8 distinct states found",
            ),
            (
                "Iter17dNestedSetPredGt1MBigCli",
                "---- MODULE Iter17dNestedSetPredGt1MBigCli ----\nEXTENDS Naturals, TLC\nCONSTANT S\nSym == Permutations(S)\nSub == {n \\in 1..5000000 : n <= 2}\nDom == S \\X Sub\nVARIABLES x, f\nInit == x \\in S /\\ f = [q \\in Dom |-> IF q[1] = x THEN 1 ELSE 0]\nNext == \\E y \\in S : x' = y /\\ f' = [f EXCEPT ![<<y, 1>>] = 2]\n====\n",
                "CONSTANT S = {m1, m2, m3}\nSYMMETRY Sym\nINIT Init\nNEXT Next\n",
                "27 states generated, 8 distinct states found",
            ),
        ];

        for &(name, src, cfg_src, expected_txt) in cases {
            let tla = spec_dir.join(format!("{name}.tla"));
            let cfg = spec_dir.join(format!("{name}.cfg"));
            fs::write(&tla, src).unwrap();
            fs::write(&cfg, cfg_src).unwrap();
            let cli_vec = vec![
                "-workers".to_owned(),
                "1".to_owned(),
                "-deadlock".to_owned(),
                "-config".to_owned(),
                cfg.to_string_lossy().into_owned(),
                tla.to_string_lossy().into_owned(),
            ];
            assert_eq!(
                super::run_check_mode(&hir_wrapper, &cli_vec),
                0,
                "{name} HIR"
            );
            assert_eq!(
                super::run_check_mode(&aot_wrapper, &cli_vec),
                0,
                "{name} AOT"
            );
            let bin = super::ensure_aot_binary(
                &spec_dir,
                name,
                &[],
                Some(&cache_dir),
                Some(&root),
                false,
            )
            .unwrap_or_else(|e| panic!("ensure_aot_binary({name}) failed: {}", e.into_message()));
            let out = Command::new(&bin)
                .args([
                    "-workers",
                    "1",
                    "-deadlock",
                    "-config",
                    &cfg.to_string_lossy(),
                    &tla.to_string_lossy(),
                ])
                .output()
                .unwrap();
            assert_eq!(out.status.code(), Some(0), "{name} bin exit");
            let stdout = String::from_utf8_lossy(&out.stdout);
            assert!(
                stdout.contains(expected_txt),
                "{name} expected `{expected_txt}` in AOT stdout, got:\n{stdout}"
            );
        }
    }

    #[cfg(not(eistla_bazel))]
    #[test]
    #[allow(clippy::too_many_lines)]
    fn f6_iter17e_gate17d_remediation_cli_aot_parity() {
        use std::fs;
        use std::process::Command;
        let manifest_dir = PathBuf::from(env!("CARGO_MANIFEST_DIR"));
        let root = manifest_dir
            .ancestors()
            .nth(2)
            .expect("workspace root")
            .to_path_buf();
        let tmp_guard = super::TempDirGuard::create("eistla_aot_f6_iter17e").expect("temp dir");
        let tmp = tmp_guard.path();
        let spec_dir = tmp.join("specs");
        let cache_dir = tmp.join("aot_cache");
        fs::create_dir_all(&spec_dir).unwrap();
        fs::create_dir_all(&cache_dir).unwrap();
        let hir_wrapper = super::WrapperFlags {
            aot: false,
            no_cache: false,
            cache_dir: None,
            eistla_root: None,
            modules: Vec::new(),
            extern_modules: Vec::new(),
        };
        let aot_wrapper = super::WrapperFlags {
            aot: true,
            no_cache: false,
            cache_dir: Some(cache_dir.clone()),
            eistla_root: Some(root.clone()),
            modules: Vec::new(),
            extern_modules: Vec::new(),
        };

        let cases: &[(&str, &str, &str, &str)] = &[
            (
                "Iter17eBNoDepthBigCli",
                "---- MODULE Iter17eBNoDepthBigCli ----\nEXTENDS Naturals\nCONSTANT S\nVARIABLES x, f\nInit == x \\in S /\\ f = [p \\in (1..5000000) \\X S |-> p[2]]\nNext == \\E y \\in S : x' = y /\\ f' = [p \\in (1..5000000) \\X S |-> p[2]]\n====\n",
                "CONSTANT S = {m1, m2, m3}\nINIT Init\nNEXT Next\n",
                "12 states generated, 3 distinct states found",
            ),
            (
                "Iter17eLocalIdBoundBigCli",
                "---- MODULE Iter17eLocalIdBoundBigCli ----\nEXTENDS Naturals\nVARIABLES x, f\nInit == x = 1 /\\ f = [k \\in 1..5000000 |-> k]\nNext == \\E u \\in {1} : x' = 3 - x /\\ f' = [k \\in 1..5000000 |-> k]\n====\n",
                "INIT Init\nNEXT Next\n",
                "3 states generated, 2 distinct states found",
            ),
            (
                "Iter17eTwoHopOpCallBigCli",
                "---- MODULE Iter17eTwoHopOpCallBigCli ----\nEXTENDS Naturals, TLC\nCONSTANT S\nSym == Permutations(S)\nVARIABLES x, y, f\nLeaf(v, q) == IF q[1] = 1 THEN v ELSE q[2]\nHop(v, q) == Leaf(v, q)\nInit == x \\in S /\\ y \\in S /\\ f = [p \\in (1..5000000) \\X S |-> Hop(x, p)]\nNext == \\E nx \\in S, ny \\in S : x' = nx /\\ y' = ny /\\ f' = [p \\in (1..5000000) \\X S |-> Hop(x, p)]\n====\n",
                "CONSTANT S = {m1, m2, m3}\nSYMMETRY Sym\nINIT Init\nNEXT Next\n",
                "54 states generated, 5 distinct states found",
            ),
            (
                "Iter17eLetBindStateVarPrimeBigCli",
                "---- MODULE Iter17eLetBindStateVarPrimeBigCli ----\nEXTENDS Naturals\nVARIABLES x, f\nInit == x = 1 /\\ f = [k \\in 1..5000000 |-> LET v == x IN IF v = 1 THEN 1 ELSE 2]\nNext == x' \\in {0, 1} /\\ f' = [k \\in 1..5000000 |-> LET v == x IN IF v' = 1 THEN 1 ELSE 2]\n====\n",
                "INIT Init\nNEXT Next\n",
                "5 states generated, 2 distinct states found",
            ),
            (
                "Iter17eLetLocalOpPrimeBigCli",
                "---- MODULE Iter17eLetLocalOpPrimeBigCli ----\nEXTENDS Naturals\nVARIABLES x, f\nInit == x = 1 /\\ f = [k \\in 1..5000000 |-> 1]\nNext == x' \\in {0, 1} /\\ f' = [k \\in 1..5000000 |-> LET L(a) == a' IN IF L(x) = 1 THEN 1 ELSE 2]\n====\n",
                "INIT Init\nNEXT Next\n",
                "5 states generated, 2 distinct states found",
            ),
            (
                "Iter17eFnInitNextBigCli",
                "---- MODULE Iter17eFnInitNextBigCli ----\nEXTENDS Naturals, TLC\nCONSTANT S\nSym == Permutations(S)\nVARIABLES x, y, z, f\nFn(a, b) == [p \\in (1..5000000) \\X S |-> IF p[1] = 1 THEN a ELSE IF p[1] = 2 THEN b ELSE p[2]]\nInit == x \\in S /\\ y \\in S /\\ z \\in S /\\ f = Fn(x, y)\nNext == \\E nx \\in S, ny \\in S : x' = nx /\\ y' = ny /\\ z' = z /\\ f' = Fn(x', y')\n====\n",
                "CONSTANT S = {m1, m2, m3}\nSYMMETRY Sym\nINIT Init\nNEXT Next\n",
                "72 states generated, 5 distinct states found",
            ),
            (
                "Iter17ePrimeOnlyLoopBigCli",
                "---- MODULE Iter17ePrimeOnlyLoopBigCli ----\nEXTENDS Naturals\nVARIABLES x, f\nInit == x = 1 /\\ f = [k \\in 1..5000000 |-> IF k = 1 THEN x ELSE k]\nNext == x' = 3 - x /\\ f' = [k \\in 1..5000000 |-> IF k = 1 THEN x' ELSE k]\n====\n",
                "INIT Init\nNEXT Next\n",
                "3 states generated, 2 distinct states found",
            ),
            (
                "Iter17ePrimeOnlyNextBigCli",
                "---- MODULE Iter17ePrimeOnlyNextBigCli ----\nEXTENDS Naturals, TLC\nCONSTANT S\nSym == Permutations(S)\nVARIABLES x, y, f\nInit == x \\in S /\\ y \\in S /\\ f = [p \\in (1..5000000) \\X S |-> IF p[1] = 1 THEN x ELSE p[2]]\nNext == \\E nx \\in S, ny \\in S : x' = nx /\\ y' = ny /\\ f' = [p \\in (1..5000000) \\X S |-> IF p[1] = 1 THEN x' ELSE p[2]]\n====\n",
                "CONSTANT S = {m1, m2, m3}\nSYMMETRY Sym\nINIT Init\nNEXT Next\n",
                "27 states generated, 2 distinct states found",
            ),
        ];

        for &(name, src, cfg_src, expected_txt) in cases {
            let tla = spec_dir.join(format!("{name}.tla"));
            let cfg = spec_dir.join(format!("{name}.cfg"));
            fs::write(&tla, src).unwrap();
            fs::write(&cfg, cfg_src).unwrap();
            let cli_vec = vec![
                "-workers".to_owned(),
                "1".to_owned(),
                "-deadlock".to_owned(),
                "-config".to_owned(),
                cfg.to_string_lossy().into_owned(),
                tla.to_string_lossy().into_owned(),
            ];
            assert_eq!(
                super::run_check_mode(&hir_wrapper, &cli_vec),
                0,
                "{name} HIR"
            );
            assert_eq!(
                super::run_check_mode(&aot_wrapper, &cli_vec),
                0,
                "{name} AOT"
            );
            let bin = super::ensure_aot_binary(
                &spec_dir,
                name,
                &[],
                Some(&cache_dir),
                Some(&root),
                false,
            )
            .unwrap_or_else(|e| panic!("ensure_aot_binary({name}) failed: {}", e.into_message()));
            let out = Command::new(&bin)
                .args([
                    "-workers",
                    "1",
                    "-deadlock",
                    "-config",
                    &cfg.to_string_lossy(),
                    &tla.to_string_lossy(),
                ])
                .output()
                .unwrap();
            assert_eq!(out.status.code(), Some(0), "{name} bin exit");
            let stdout = String::from_utf8_lossy(&out.stdout);
            assert!(
                stdout.contains(expected_txt),
                "{name} expected `{expected_txt}` in AOT stdout, got:\n{stdout}"
            );
        }
    }

    #[cfg(not(eistla_bazel))]
    #[test]
    #[allow(clippy::too_many_lines)]
    fn f6_iter17f_gate17e_remediation_cli_aot_parity() {
        use std::fmt::Write as _;
        use std::fs;
        use std::process::Command;

        let manifest_dir = PathBuf::from(env!("CARGO_MANIFEST_DIR"));
        let root = manifest_dir
            .ancestors()
            .nth(2)
            .expect("workspace root")
            .to_path_buf();
        let tmp_guard = super::TempDirGuard::create("eistla_aot_f6_iter17f").expect("temp dir");
        let tmp = tmp_guard.path();
        let spec_dir = tmp.join("specs");
        let cache_dir = tmp.join("aot_cache");
        fs::create_dir_all(&spec_dir).unwrap();
        fs::create_dir_all(&cache_dir).unwrap();
        let hir_wrapper = super::WrapperFlags {
            aot: false,
            no_cache: false,
            cache_dir: None,
            eistla_root: None,
            modules: Vec::new(),
            extern_modules: Vec::new(),
        };
        let aot_wrapper = super::WrapperFlags {
            aot: true,
            no_cache: false,
            cache_dir: Some(cache_dir.clone()),
            eistla_root: Some(root.clone()),
            modules: Vec::new(),
            extern_modules: Vec::new(),
        };

        let mut wide_vars = String::new();
        let mut wide_init = String::new();
        let mut wide_unch = String::new();
        for i in 0..132usize {
            let _ = write!(wide_vars, ", v{i}");
            let _ = write!(wide_init, " /\\ v{i} = 0");
            if i > 0 {
                wide_unch.push_str(", ");
            }
            let _ = write!(wide_unch, "v{i}");
        }
        let wide_src = format!(
            "---- MODULE Iter17fEnabled132VarsCli ----\nEXTENDS Integers\nVARIABLES x{wide_vars}\nInit == x = 0 /\\ ENABLED (UNCHANGED x){wide_init}\nNext == x' = 1 - x /\\ UNCHANGED <<{wide_unch}>>\n====\n"
        );

        let cases: &[(&str, &str, &str, i32, &str)] = &[
            (
                "Iter17fNestedLetCaptureBigCli",
                "---- MODULE Iter17fNestedLetCaptureBigCli ----\nEXTENDS Integers\nVARIABLES x, f\nInit == x = 1 /\\ f = [k \\in 1..5000000 |-> {1}]\nNext == x' \\in {1, 2} /\\ f' = [k \\in 1..5000000 |-> LET a == x' + 1 IN LET g(u) == a + u + (k % 2) IN {j \\in {1, 2} : g(j) >= 4}]\n====\n",
                "INIT Init\nNEXT Next\nCHECK_DEADLOCK FALSE\n",
                0,
                "7 states generated, 3 distinct states found",
            ),
            (
                "Iter17fLetAtomPrimeFoldBigCli",
                "---- MODULE Iter17fLetAtomPrimeFoldBigCli ----\nEXTENDS Integers\nCONSTANTS A, B\nVARIABLES x, f\nInit == x = A /\\ f = [k \\in 1..5000000 |-> A]\nNext == x' \\in {A, B} /\\ (f' = [k \\in 1..5000000 |-> LET m == x' IN LET r == m IN r] \\/ f' = [k \\in 1..5000000 |-> x'])\n====\n",
                "CONSTANTS A = A\nB = B\nINIT Init\nNEXT Next\nCHECK_DEADLOCK FALSE\n",
                0,
                "9 states generated, 2 distinct states found",
            ),
            (
                "Iter17fModelValLetInlineBigCli",
                "---- MODULE Iter17fModelValLetInlineBigCli ----\nEXTENDS Integers\nCONSTANTS A, B\nVARIABLES x, f\nWrap(v) == v\nInit == x = A /\\ f = [k \\in 1..5000000 |-> A]\nNext == x' \\in {A, B} /\\ (f' = [k \\in 1..5000000 |-> LET m == Wrap(x') IN m] \\/ f' = [k \\in 1..5000000 |-> Wrap(x')])\n====\n",
                "CONSTANTS A = A\nB = B\nINIT Init\nNEXT Next\nCHECK_DEADLOCK FALSE\n",
                0,
                "9 states generated, 2 distinct states found",
            ),
            (
                "Iter17fHo2HopLocalOpBigCli",
                "---- MODULE Iter17fHo2HopLocalOpBigCli ----\nEXTENDS Integers\nVARIABLES x, f\nH1(Op(_), v) == Op(v)\nH2(Op(_), v) == H1(Op, v)\nHelper(a) == LET t == a IN t'\nInit == x = 1 /\\ f = [k \\in 1..5000000 |-> 1]\nNext == x' \\in {1, 2} /\\ (f' = [k \\in 1..5000000 |-> H2(Helper, x)] \\/ f' = [k \\in 1..5000000 |-> x'])\n====\n",
                "INIT Init\nNEXT Next\nCHECK_DEADLOCK FALSE\n",
                0,
                "9 states generated, 2 distinct states found",
            ),
            (
                "Iter17fLetShadowReentrancyBigCli",
                "---- MODULE Iter17fLetShadowReentrancyBigCli ----\nEXTENDS Integers\nVARIABLES x, y, f\nOuter(a, b) == LET x_loc == a IN x_loc + b\nInit == x = 0 /\\ y = 1 /\\ f = [k \\in 1..5000000 |-> 1]\nNext == x' \\in {0, 1} /\\ y' \\in {1, 2} /\\ (f' = [k \\in 1..5000000 |-> LET x_loc == 100 IN Outer(x', y')] \\/ f' = [k \\in 1..5000000 |-> x' + y'])\n====\n",
                "INIT Init\nNEXT Next\nCHECK_DEADLOCK FALSE\n",
                0,
                "33 states generated, 4 distinct states found",
            ),
            (
                "Iter17fExceptPrimeUnchangedBigCli",
                "---- MODULE Iter17fExceptPrimeUnchangedBigCli ----\nEXTENDS Integers\nVARIABLES x, f\nInit == x \\in {1, 2} /\\ f = [k \\in 1..5000000 |-> IF k = 1 THEN x ELSE k]\nNext == x' \\in {1, 2} /\\ (f' = [f EXCEPT ![1] = x'] \\/ f' = [k \\in 1..5000000 |-> IF k = 1 THEN x' ELSE k])\n====\n",
                "INIT Init\nNEXT Next\nCHECK_DEADLOCK FALSE\n",
                0,
                "10 states generated, 2 distinct states found",
            ),
            (
                "Iter17fEnabledInLazyFuncBigCli",
                "---- MODULE Iter17fEnabledInLazyFuncBigCli ----\nEXTENDS Integers\nVARIABLES x, f\nAct == x = 0 /\\ x' = 1\nInit == x = 0 /\\ f = [k \\in 1..5000000 |-> IF ENABLED Act THEN 1 ELSE 0]\nNext == x' \\in {0, 1} /\\ f' = [k \\in 1..5000000 |-> IF ENABLED Act THEN 1 ELSE 0]\n====\n",
                "INIT Init\nNEXT Next\nCHECK_DEADLOCK FALSE\n",
                0,
                "9 states generated, 4 distinct states found",
            ),
            (
                "Iter17fLetPrimeInEnabledBigCli",
                "---- MODULE Iter17fLetPrimeInEnabledBigCli ----\nEXTENDS Integers\nVARIABLES x, f\nAct == x = 0 /\\ x' = 1\nInit == x = 0 /\\ f = [k \\in 1..5000000 |-> ENABLED Act]\nNext == x' \\in {0, 1} /\\ f' = [k \\in 1..5000000 |-> LET t == x' IN (ENABLED Act) /\\ (t = 1)]\n====\n",
                "INIT Init\nNEXT Next\nCHECK_DEADLOCK FALSE\n",
                0,
                "9 states generated, 4 distinct states found",
            ),
            (
                "Iter17fUnchangedEnabledInitBigCli",
                "---- MODULE Iter17fUnchangedEnabledInitBigCli ----\nEXTENDS Integers\nVARIABLES x, y, f\nInit == x = 0 /\\ ENABLED (UNCHANGED x) /\\ y = 0 /\\ f = [k \\in 1..5000000 |-> ENABLED (UNCHANGED x)]\nNext == x' \\in {0, 1} /\\ y' = 1 - y /\\ UNCHANGED f\n====\n",
                "INIT Init\nNEXT Next\nCHECK_DEADLOCK FALSE\n",
                0,
                "9 states generated, 4 distinct states found",
            ),
            (
                "Iter17fEnabledCapturesLazySmallCli",
                "---- MODULE Iter17fEnabledCapturesLazySmallCli ----\nEXTENDS Integers\nVARIABLES x, f\nAct == f' = f /\\ x' = x\nInit == x = 0 /\\ f = [k \\in 1..4 |-> ENABLED Act]\nNext == UNCHANGED <<x, f>>\n====\n",
                "INIT Init\nNEXT Next\nCHECK_DEADLOCK FALSE\n",
                75,
                "",
            ),
            (
                "Iter17fExceptDomainAlphaBigCli",
                "---- MODULE Iter17fExceptDomainAlphaBigCli ----\nEXTENDS Integers\nVARIABLES x, f\nBase1 == [p \\in 1..5000000 |-> p]\nBase2 == [q \\in 1..5000000 |-> q]\nInit == x = 0 /\\ f = [k \\in DOMAIN ([Base1 EXCEPT ![1] = @ + x]) |-> x]\nNext == x' \\in {0, 1} /\\ (f' = [k \\in DOMAIN ([Base1 EXCEPT ![1] = @ + x']) |-> x'] \\/ f' = [k \\in DOMAIN ([Base2 EXCEPT ![1] = @ + x']) |-> x'])\n====\n",
                "INIT Init\nNEXT Next\nCHECK_DEADLOCK FALSE\n",
                0,
                "9 states generated, 2 distinct states found",
            ),
            (
                "Iter17fEnabled132VarsCli",
                &wide_src,
                "INIT Init\nNEXT Next\nCHECK_DEADLOCK FALSE\n",
                0,
                "3 states generated, 2 distinct states found",
            ),
        ];

        for &(name, src, cfg_src, exp_exit, expected_txt) in cases {
            let tla = spec_dir.join(format!("{name}.tla"));
            let cfg = spec_dir.join(format!("{name}.cfg"));
            fs::write(&tla, src).unwrap();
            fs::write(&cfg, cfg_src).unwrap();
            let cli_vec = vec![
                "-workers".to_owned(),
                "1".to_owned(),
                "-deadlock".to_owned(),
                "-config".to_owned(),
                cfg.to_string_lossy().into_owned(),
                tla.to_string_lossy().into_owned(),
            ];
            assert_eq!(
                super::run_check_mode(&hir_wrapper, &cli_vec),
                exp_exit,
                "{name} HIR"
            );
            assert_eq!(
                super::run_check_mode(&aot_wrapper, &cli_vec),
                exp_exit,
                "{name} AOT"
            );
            let bin = super::ensure_aot_binary(
                &spec_dir,
                name,
                &[],
                Some(&cache_dir),
                Some(&root),
                false,
            )
            .unwrap_or_else(|e| panic!("ensure_aot_binary({name}) failed: {}", e.into_message()));
            let out = Command::new(&bin)
                .args([
                    "-workers",
                    "1",
                    "-deadlock",
                    "-config",
                    &cfg.to_string_lossy(),
                    &tla.to_string_lossy(),
                ])
                .output()
                .unwrap();
            assert_eq!(out.status.code(), Some(exp_exit), "{name} bin exit");
            if !expected_txt.is_empty() {
                let stdout = String::from_utf8_lossy(&out.stdout);
                assert!(
                    stdout.contains(expected_txt),
                    "{name} expected `{expected_txt}` in AOT stdout, got:\n{stdout}"
                );
            }
        }
    }

    #[cfg(not(eistla_bazel))]
    #[test]
    #[allow(clippy::too_many_lines)]
    fn f6_iter17g_symmetry_lazy_const_cli_aot_parity() {
        use std::fs;
        use std::process::Command;

        let manifest_dir = PathBuf::from(env!("CARGO_MANIFEST_DIR"));
        let root = manifest_dir
            .ancestors()
            .nth(2)
            .expect("workspace root")
            .to_path_buf();
        let tmp_guard = super::TempDirGuard::create("eistla_aot_f6_iter17g").expect("temp dir");
        let tmp = tmp_guard.path();
        let spec_dir = tmp.join("specs");
        let cache_dir = tmp.join("aot_cache");
        fs::create_dir_all(&spec_dir).unwrap();
        fs::create_dir_all(&cache_dir).unwrap();
        let hir_wrapper = super::WrapperFlags {
            aot: false,
            no_cache: false,
            cache_dir: None,
            eistla_root: None,
            modules: Vec::new(),
            extern_modules: Vec::new(),
        };
        let aot_wrapper = super::WrapperFlags {
            aot: true,
            no_cache: false,
            cache_dir: Some(cache_dir.clone()),
            eistla_root: Some(root.clone()),
            modules: Vec::new(),
            extern_modules: Vec::new(),
        };
        let sym_cfg = "CONSTANTS\n    S = {m1, m2, m3}\n    m1 = m1\nSYMMETRY Sym\nINIT Init\nNEXT Next\nCHECK_DEADLOCK FALSE\n";
        let cases: &[(&str, &str, &str)] = &[
            (
                "Iter17gSymLazyOverrideSmallCli",
                "---- MODULE Iter17gSymLazyOverrideSmallCli ----\nEXTENDS Integers, TLC\nCONSTANTS S, m1\nVARIABLES x, f\nSym == Permutations(S)\nInit == x \\in S /\\ f = [k \\in 1..3 |-> IF k = 1 THEN x ELSE m1]\nNext == \\E nx \\in S : x' = nx /\\ (f' = [f EXCEPT ![1] = x'] \\/ f' = [k \\in 1..3 |-> IF k = 1 THEN x' ELSE m1])\n====\n",
                "15 states generated, 2 distinct states found",
            ),
            (
                "Iter17gSymLazyOverrideBigCli",
                "---- MODULE Iter17gSymLazyOverrideBigCli ----\nEXTENDS Integers, TLC\nCONSTANTS S, m1\nVARIABLES x, f\nSym == Permutations(S)\nInit == x \\in S /\\ f = [k \\in 1..5000000 |-> IF k = 1 THEN x ELSE m1]\nNext == \\E nx \\in S : x' = nx /\\ (f' = [f EXCEPT ![1] = x'] \\/ f' = [k \\in 1..5000000 |-> IF k = 1 THEN x' ELSE m1])\n====\n",
                "15 states generated, 2 distinct states found",
            ),
            (
                "Iter17gSymSetPredConstSmallCli",
                "---- MODULE Iter17gSymSetPredConstSmallCli ----\nEXTENDS Integers, TLC\nCONSTANTS S, m1\nVARIABLES x, A\nSym == Permutations(S)\nInit == x \\in S /\\ A = {k \\in 1..3 : (k = 1 /\\ x = m1) \\/ k > 1}\nNext == \\E nx \\in S : x' = nx /\\ (A' = {k \\in 1..3 : (k = 1 /\\ x' = m1) \\/ k > 1} \\/ UNCHANGED A)\n====\n",
                "15 states generated, 2 distinct states found",
            ),
            (
                "Iter17gSymSetPredConstBigCli",
                "---- MODULE Iter17gSymSetPredConstBigCli ----\nEXTENDS Integers, TLC\nCONSTANTS S, m1\nVARIABLES x, A\nSym == Permutations(S)\nInit == x \\in S /\\ A = {k \\in 1..5000000 : (k = 1 /\\ x = m1) \\/ k > 1}\nNext == \\E nx \\in S : x' = nx /\\ (A' = {k \\in 1..5000000 : (k = 1 /\\ x' = m1) \\/ k > 1} \\/ UNCHANGED A)\n====\n",
                "15 states generated, 2 distinct states found",
            ),
            (
                "Iter17gSymLazyOpConstSmallCli",
                "---- MODULE Iter17gSymLazyOpConstSmallCli ----\nEXTENDS Integers, TLC\nCONSTANTS S, m1\nVARIABLES x, f\nSym == Permutations(S)\nHelper(k, v) == IF k = 1 THEN v ELSE m1\nInit == x \\in S /\\ f = [k \\in 1..3 |-> Helper(k, x)]\nNext == \\E nx \\in S : x' = nx /\\ (f' = [f EXCEPT ![1] = x'] \\/ f' = [k \\in 1..3 |-> Helper(k, x')])\n====\n",
                "15 states generated, 2 distinct states found",
            ),
            (
                "Iter17gSymLazyOpConstBigCli",
                "---- MODULE Iter17gSymLazyOpConstBigCli ----\nEXTENDS Integers, TLC\nCONSTANTS S, m1\nVARIABLES x, f\nSym == Permutations(S)\nHelper(k, v) == IF k = 1 THEN v ELSE m1\nInit == x \\in S /\\ f = [k \\in 1..5000000 |-> Helper(k, x)]\nNext == \\E nx \\in S : x' = nx /\\ (f' = [f EXCEPT ![1] = x'] \\/ f' = [k \\in 1..5000000 |-> Helper(k, x')])\n====\n",
                "15 states generated, 2 distinct states found",
            ),
        ];

        for &(name, src, expected_txt) in cases {
            let tla = spec_dir.join(format!("{name}.tla"));
            let cfg = spec_dir.join(format!("{name}.cfg"));
            fs::write(&tla, src).unwrap();
            fs::write(&cfg, sym_cfg).unwrap();
            let cli_vec = vec![
                "-workers".to_owned(),
                "1".to_owned(),
                "-deadlock".to_owned(),
                "-config".to_owned(),
                cfg.to_string_lossy().into_owned(),
                tla.to_string_lossy().into_owned(),
            ];
            assert_eq!(
                super::run_check_mode(&hir_wrapper, &cli_vec),
                0,
                "{name} HIR"
            );
            assert_eq!(
                super::run_check_mode(&aot_wrapper, &cli_vec),
                0,
                "{name} AOT"
            );
            let bin = super::ensure_aot_binary(
                &spec_dir,
                name,
                &[],
                Some(&cache_dir),
                Some(&root),
                false,
            )
            .unwrap_or_else(|e| panic!("ensure_aot_binary({name}) failed: {}", e.into_message()));
            let out = Command::new(&bin)
                .args([
                    "-workers",
                    "1",
                    "-deadlock",
                    "-config",
                    &cfg.to_string_lossy(),
                    &tla.to_string_lossy(),
                ])
                .output()
                .unwrap();
            assert_eq!(out.status.code(), Some(0), "{name} bin exit");
            let stdout = String::from_utf8_lossy(&out.stdout);
            assert!(
                stdout.contains(expected_txt),
                "{name} expected `{expected_txt}` in AOT stdout, got:\n{stdout}"
            );
        }
    }

    #[cfg(not(eistla_bazel))]
    #[test]
    #[allow(clippy::too_many_lines)]
    fn f6_iter17h_wire_fold_let_and_rec_prime_cli_aot_parity() {
        use std::fs;
        use std::process::Command;

        let manifest_dir = PathBuf::from(env!("CARGO_MANIFEST_DIR"));
        let root = manifest_dir
            .ancestors()
            .nth(2)
            .expect("workspace root")
            .to_path_buf();
        let tmp_guard = super::TempDirGuard::create("eistla_aot_f6_iter17h").expect("temp dir");
        let tmp = tmp_guard.path();
        let spec_dir = tmp.join("specs");
        let cache_dir = tmp.join("aot_cache");
        fs::create_dir_all(&spec_dir).unwrap();
        fs::create_dir_all(&cache_dir).unwrap();
        let hir_wrapper = super::WrapperFlags {
            aot: false,
            no_cache: false,
            cache_dir: None,
            eistla_root: None,
            modules: Vec::new(),
            extern_modules: Vec::new(),
        };
        let aot_wrapper = super::WrapperFlags {
            aot: true,
            no_cache: false,
            cache_dir: Some(cache_dir.clone()),
            eistla_root: Some(root.clone()),
            modules: Vec::new(),
            extern_modules: Vec::new(),
        };
        let sym_cfg = "CONSTANTS\n    S = {m1, m2, m3}\n    m1 = m1\nSYMMETRY Sym\nINIT Init\nNEXT Next\nCHECK_DEADLOCK FALSE\n";
        let sym_two_cfg = "CONSTANTS\n    S = {m1, m2, m3}\n    m1 = m1\n    m2 = m2\nSYMMETRY Sym\nINIT Init\nNEXT Next\nCHECK_DEADLOCK FALSE\n";
        let plain_cfg = "INIT Init\nNEXT Next\nCHECK_DEADLOCK FALSE\n";
        let cases: &[(&str, &str, &str, &str)] = &[
            (
                "Iter17hSymUnfoldedLetOpSmallCli",
                "---- MODULE Iter17hSymUnfoldedLetOpSmallCli ----\nEXTENDS Integers, TLC\nCONSTANTS S, m1\nVARIABLES x, f\nSym == Permutations(S)\nInit == x \\in S /\\ f = [k \\in 1..3 |-> IF k = 1 THEN x ELSE m1]\nNext == \\E nx \\in S : x' = nx /\\ f' = [k \\in 1..3 |-> LET G(u) == IF u = 1 THEN x' ELSE m1 IN G(k)]\n====\n",
                sym_cfg,
                "9 states generated, 2 distinct states found",
            ),
            (
                "Iter17hSymUnfoldedLetOpBigCli",
                "---- MODULE Iter17hSymUnfoldedLetOpBigCli ----\nEXTENDS Integers, TLC\nCONSTANTS S, m1\nVARIABLES x, f\nSym == Permutations(S)\nInit == x \\in S /\\ f = [k \\in 1..5000000 |-> IF k = 1 THEN x ELSE m1]\nNext == \\E nx \\in S : x' = nx /\\ f' = [k \\in 1..5000000 |-> LET G(u) == IF u = 1 THEN x' ELSE m1 IN G(k)]\n====\n",
                sym_cfg,
                "9 states generated, 2 distinct states found",
            ),
            (
                "Iter17hLambdaLetSymLazySmallCli",
                "---- MODULE Iter17hLambdaLetSymLazySmallCli ----\nEXTENDS Integers, TLC\nCONSTANTS S, m1, m2\nVARIABLES x, f\nSym == Permutations(S)\nApply2(Op(_, _), a, b) == Op(a, b)\nInit == x \\in S /\\ f = [k \\in 1..3 |-> LET L(u, v) == IF u = 1 THEN v ELSE m2 IN Apply2(L, k, x)]\nNext == \\E nx \\in S : x' = nx /\\ (f' = [f EXCEPT ![1] = x'] \\/ f' = [k \\in 1..3 |-> Apply2(LAMBDA u, v : IF u = 1 THEN v ELSE m2, k, x')])\n====\n",
                sym_two_cfg,
                "15 states generated, 2 distinct states found",
            ),
            (
                "Iter17hLambdaLetSymLazyBigCli",
                "---- MODULE Iter17hLambdaLetSymLazyBigCli ----\nEXTENDS Integers, TLC\nCONSTANTS S, m1, m2\nVARIABLES x, f\nSym == Permutations(S)\nApply2(Op(_, _), a, b) == Op(a, b)\nInit == x \\in S /\\ f = [k \\in 1..5000000 |-> LET L(u, v) == IF u = 1 THEN v ELSE m2 IN Apply2(L, k, x)]\nNext == \\E nx \\in S : x' = nx /\\ (f' = [f EXCEPT ![1] = x'] \\/ f' = [k \\in 1..5000000 |-> Apply2(LAMBDA u, v : IF u = 1 THEN v ELSE m2, k, x')])\n====\n",
                sym_two_cfg,
                "15 states generated, 2 distinct states found",
            ),
            (
                "Iter17hLetAliasInHelperSmallCli",
                "---- MODULE Iter17hLetAliasInHelperSmallCli ----\nEXTENDS Integers, TLC\nCONSTANTS S, m1\nVARIABLES x, f\nSym == Permutations(S)\nHelper(k, v) == LET u == k IN IF u = 1 THEN v ELSE m1\nInit == x \\in S /\\ f = [k \\in 1..3 |-> Helper(k, x)]\nNext == \\E nx \\in S : x' = nx /\\ (f' = [f EXCEPT ![1] = x'] \\/ f' = [k \\in 1..3 |-> Helper(k, x')])\n====\n",
                sym_cfg,
                "15 states generated, 2 distinct states found",
            ),
            (
                "Iter17hLetAliasInHelperBigCli",
                "---- MODULE Iter17hLetAliasInHelperBigCli ----\nEXTENDS Integers, TLC\nCONSTANTS S, m1\nVARIABLES x, f\nSym == Permutations(S)\nHelper(k, v) == LET u == k IN IF u = 1 THEN v ELSE m1\nInit == x \\in S /\\ f = [k \\in 1..5000000 |-> Helper(k, x)]\nNext == \\E nx \\in S : x' = nx /\\ (f' = [f EXCEPT ![1] = x'] \\/ f' = [k \\in 1..5000000 |-> Helper(k, x')])\n====\n",
                sym_cfg,
                "15 states generated, 2 distinct states found",
            ),
            (
                "Iter17hLetShadowFreshenSmallCli",
                "---- MODULE Iter17hLetShadowFreshenSmallCli ----\nEXTENDS Integers, TLC\nCONSTANTS S, m1\nVARIABLES x, f\nSym == Permutations(S)\nInner(a, b) == IF a = 1 THEN b ELSE m1\nHelper(k, v) == LET u == k + 0 IN IF u = 1 THEN v ELSE Inner(u, v)\nInit == x \\in S /\\ f = [k \\in 1..3 |-> Helper(k, x)]\nNext == \\E nx \\in S : x' = nx /\\ (f' = [f EXCEPT ![1] = x'] \\/ f' = [k \\in 1..3 |-> Helper(k, x')])\n====\n",
                sym_cfg,
                "15 states generated, 2 distinct states found",
            ),
            (
                "Iter17hLetShadowFreshenBigCli",
                "---- MODULE Iter17hLetShadowFreshenBigCli ----\nEXTENDS Integers, TLC\nCONSTANTS S, m1\nVARIABLES x, f\nSym == Permutations(S)\nInner(a, b) == IF a = 1 THEN b ELSE m1\nHelper(k, v) == LET u == k + 0 IN IF u = 1 THEN v ELSE Inner(u, v)\nInit == x \\in S /\\ f = [k \\in 1..5000000 |-> Helper(k, x)]\nNext == \\E nx \\in S : x' = nx /\\ (f' = [f EXCEPT ![1] = x'] \\/ f' = [k \\in 1..5000000 |-> Helper(k, x')])\n====\n",
                sym_cfg,
                "15 states generated, 2 distinct states found",
            ),
            (
                "Iter17hNestedOpChainShadowSmallCli",
                "---- MODULE Iter17hNestedOpChainShadowSmallCli ----\nEXTENDS Integers, TLC\nCONSTANTS S, m1, m2\nVARIABLES x, f\nSym == Permutations(S)\nInner(k, v) == LET a == IF k = 1 THEN v ELSE m2\n                   k1 == k + 0\n               IN IF k1 = 1 THEN a ELSE m1\nMid(k, v) == LET x1 == Inner(k, v)\n                 x2 == Inner(2, m1)\n             IN IF k = 1 THEN x1 ELSE x2\nOuter(k, v) == LET a == Mid(k, v)\n                   v2 == [j \\in {1, 2} |-> IF j = 1 THEN a ELSE m1]\n               IN v2[1]\nInit == x \\in S /\\ f = [k \\in 1..3 |-> Outer(k, x)]\nNext == \\E nx \\in S : x' = nx /\\ (f' = [f EXCEPT ![1] = x'] \\/ f' = [k \\in 1..3 |-> Outer(k, x')])\n====\n",
                sym_two_cfg,
                "15 states generated, 2 distinct states found",
            ),
            (
                "Iter17hNestedOpChainShadowBigCli",
                "---- MODULE Iter17hNestedOpChainShadowBigCli ----\nEXTENDS Integers, TLC\nCONSTANTS S, m1, m2\nVARIABLES x, f\nSym == Permutations(S)\nInner(k, v) == LET a == IF k = 1 THEN v ELSE m2\n                   k1 == k + 0\n               IN IF k1 = 1 THEN a ELSE m1\nMid(k, v) == LET x1 == Inner(k, v)\n                 x2 == Inner(2, m1)\n             IN IF k = 1 THEN x1 ELSE x2\nOuter(k, v) == LET a == Mid(k, v)\n                   v2 == [j \\in {1, 2} |-> IF j = 1 THEN a ELSE m1]\n               IN v2[1]\nInit == x \\in S /\\ f = [k \\in 1..5000000 |-> Outer(k, x)]\nNext == \\E nx \\in S : x' = nx /\\ (f' = [f EXCEPT ![1] = x'] \\/ f' = [k \\in 1..5000000 |-> Outer(k, x')])\n====\n",
                sym_two_cfg,
                "15 states generated, 2 distinct states found",
            ),
            (
                "Iter17hRecPrimeSmallCli",
                "---- MODULE Iter17hRecPrimeSmallCli ----\nEXTENDS Integers\nVARIABLES x, f\nRECURSIVE R(_, _)\nR(k, v) == IF k <= 1 THEN v ELSE R(1, v)\nInit == x \\in {1, 2} /\\ f = [k \\in 1..3 |-> R(k, x)]\nNext == \\E nx \\in {1, 2} : x' = nx /\\ f' = [k \\in 1..3 |-> R(k, x')]\n====\n",
                plain_cfg,
                "6 states generated, 2 distinct states found",
            ),
            (
                "Iter17hRecPrimeBigCli",
                "---- MODULE Iter17hRecPrimeBigCli ----\nEXTENDS Integers\nVARIABLES x, f\nRECURSIVE R(_, _)\nR(k, v) == IF k <= 1 THEN v ELSE R(1, v)\nInit == x \\in {1, 2} /\\ f = [k \\in 1..5000000 |-> R(k, x)]\nNext == \\E nx \\in {1, 2} : x' = nx /\\ f' = [k \\in 1..5000000 |-> R(k, x')]\n====\n",
                plain_cfg,
                "6 states generated, 2 distinct states found",
            ),
            (
                "Iter17hRecSetPredMultiHopSmallCli",
                "---- MODULE Iter17hRecSetPredMultiHopSmallCli ----\nEXTENDS Integers, TLC\nCONSTANTS S, m1\nVARIABLES x, A\nSym == Permutations(S)\nRECURSIVE R(_, _)\nR(k, v) == IF k <= 1 THEN v ELSE R(1, v)\nHop(k, v) == R(k, v)\nInit == x \\in S /\\ A = {k \\in 1..3 : (k = 1 /\\ Hop(k, x) = m1) \\/ k > 1}\nNext == \\E nx \\in S : x' = nx /\\ (A' = {k \\in 1..3 : (k = 1 /\\ Hop(k, x') = m1) \\/ k > 1} \\/ A' = ({k \\in 1..3 : (k = 1 /\\ Hop(k, x) = m1) \\/ k > 1})')\n====\n",
                sym_cfg,
                "15 states generated, 2 distinct states found",
            ),
            (
                "Iter17hRecSetPredMultiHopBigCli",
                "---- MODULE Iter17hRecSetPredMultiHopBigCli ----\nEXTENDS Integers, TLC\nCONSTANTS S, m1\nVARIABLES x, A\nSym == Permutations(S)\nRECURSIVE R(_, _)\nR(k, v) == IF k <= 1 THEN v ELSE R(1, v)\nHop(k, v) == R(k, v)\nInit == x \\in S /\\ A = {k \\in 1..5000000 : (k = 1 /\\ Hop(k, x) = m1) \\/ k > 1}\nNext == \\E nx \\in S : x' = nx /\\ (A' = {k \\in 1..5000000 : (k = 1 /\\ Hop(k, x') = m1) \\/ k > 1} \\/ A' = ({k \\in 1..5000000 : (k = 1 /\\ Hop(k, x) = m1) \\/ k > 1})')\n====\n",
                sym_cfg,
                "15 states generated, 2 distinct states found",
            ),
            (
                "Iter17hRecLazyConstMultiHopSmallCli",
                "---- MODULE Iter17hRecLazyConstMultiHopSmallCli ----\nEXTENDS Integers, TLC\nCONSTANTS S, m1\nVARIABLES x, f\nSym == Permutations(S)\nRECURSIVE R(_, _)\nR(k, v) == IF k <= 1 THEN v ELSE R(1, v)\nHop(k, v) == R(k, v)\nInit == x \\in S /\\ f = [k \\in 1..3 |-> Hop(k, x)]\nNext == \\E nx \\in S : x' = nx /\\ (f' = [k \\in 1..3 |-> Hop(k, x')] \\/ f' = ([k \\in 1..3 |-> Hop(k, x)])' \\/ UNCHANGED f)\n====\n",
                sym_cfg,
                "21 states generated, 2 distinct states found",
            ),
            (
                "Iter17hRecLazyConstMultiHopBigCli",
                "---- MODULE Iter17hRecLazyConstMultiHopBigCli ----\nEXTENDS Integers, TLC\nCONSTANTS S, m1\nVARIABLES x, f\nSym == Permutations(S)\nRECURSIVE R(_, _)\nR(k, v) == IF k <= 1 THEN v ELSE R(1, v)\nHop(k, v) == R(k, v)\nInit == x \\in S /\\ f = [k \\in 1..5000000 |-> Hop(k, x)]\nNext == \\E nx \\in S : x' = nx /\\ (f' = [k \\in 1..5000000 |-> Hop(k, x')] \\/ f' = ([k \\in 1..5000000 |-> Hop(k, x)])' \\/ UNCHANGED f)\n====\n",
                sym_cfg,
                "21 states generated, 2 distinct states found",
            ),
        ];

        for &(name, src, cfg_src, expected_txt) in cases {
            let tla = spec_dir.join(format!("{name}.tla"));
            let cfg = spec_dir.join(format!("{name}.cfg"));
            fs::write(&tla, src).unwrap();
            fs::write(&cfg, cfg_src).unwrap();
            let cli_vec = vec![
                "-workers".to_owned(),
                "1".to_owned(),
                "-deadlock".to_owned(),
                "-config".to_owned(),
                cfg.to_string_lossy().into_owned(),
                tla.to_string_lossy().into_owned(),
            ];
            assert_eq!(
                super::run_check_mode(&hir_wrapper, &cli_vec),
                0,
                "{name} HIR"
            );
            assert_eq!(
                super::run_check_mode(&aot_wrapper, &cli_vec),
                0,
                "{name} AOT"
            );
            let bin = super::ensure_aot_binary(
                &spec_dir,
                name,
                &[],
                Some(&cache_dir),
                Some(&root),
                false,
            )
            .unwrap_or_else(|e| panic!("ensure_aot_binary({name}) failed: {}", e.into_message()));
            let out = Command::new(&bin)
                .args([
                    "-workers",
                    "1",
                    "-deadlock",
                    "-config",
                    &cfg.to_string_lossy(),
                    &tla.to_string_lossy(),
                ])
                .output()
                .unwrap();
            assert_eq!(out.status.code(), Some(0), "{name} bin exit");
            let stdout = String::from_utf8_lossy(&out.stdout);
            assert!(
                stdout.contains(expected_txt),
                "{name} expected `{expected_txt}` in AOT stdout, got:\n{stdout}"
            );
        }
    }

    #[cfg(not(eistla_bazel))]
    #[test]
    #[allow(clippy::too_many_lines)]
    fn f6_iter17i_remediation_cli_aot_and_codegen_parity() {
        use std::fs;
        use std::process::Command;

        let manifest_dir = PathBuf::from(env!("CARGO_MANIFEST_DIR"));
        let root = manifest_dir
            .ancestors()
            .nth(2)
            .expect("workspace root")
            .to_path_buf();
        let tmp_guard = super::TempDirGuard::create("eistla_aot_f6_iter17i").expect("temp dir");
        let tmp = tmp_guard.path();
        let spec_dir = tmp.join("specs");
        let cache_dir = tmp.join("aot_cache");
        fs::create_dir_all(&spec_dir).unwrap();
        fs::create_dir_all(&cache_dir).unwrap();
        let hir_wrapper = super::WrapperFlags {
            aot: false,
            no_cache: false,
            cache_dir: None,
            eistla_root: None,
            modules: Vec::new(),
            extern_modules: Vec::new(),
        };
        let aot_wrapper = super::WrapperFlags {
            aot: true,
            no_cache: false,
            cache_dir: Some(cache_dir.clone()),
            eistla_root: Some(root.clone()),
            modules: Vec::new(),
            extern_modules: Vec::new(),
        };
        let sym_cfg = "CONSTANTS\n    S = {m1, m2, m3}\n    m1 = m1\nSYMMETRY Sym\nINIT Init\nNEXT Next\nCHECK_DEADLOCK FALSE\n";
        let sym_two_cfg = "CONSTANTS\n    S = {m1, m2, m3}\n    m1 = m1\n    m2 = m2\nSYMMETRY Sym\nINIT Init\nNEXT Next\nCHECK_DEADLOCK FALSE\n";
        let plain_cfg = "INIT Init\nNEXT Next\nCHECK_DEADLOCK FALSE\n";
        let cases: &[(&str, &str, &str, bool, &str)] = &[
            (
                "Iter17iDirectLetAliasSmallCli",
                "---- MODULE Iter17iDirectLetAliasSmallCli ----\nEXTENDS Integers, TLC\nCONSTANTS S, m1\nVARIABLES x, f\nSym == Permutations(S)\nInit == x \\in S /\\ f = [k \\in 1..3 |-> LET u == k IN IF u = 1 THEN x ELSE m1]\nNext == \\E nx \\in S : x' = nx /\\ (f' = [f EXCEPT ![1] = x'] \\/ f' = [k \\in 1..3 |-> LET u == k IN IF u = 1 THEN x' ELSE m1])\n====\n",
                sym_cfg,
                true,
                "15 states generated, 2 distinct states found",
            ),
            (
                "Iter17iDirectLetAliasBigCli",
                "---- MODULE Iter17iDirectLetAliasBigCli ----\nEXTENDS Integers, TLC\nCONSTANTS S, m1\nVARIABLES x, f\nSym == Permutations(S)\nInit == x \\in S /\\ f = [k \\in 1..5000000 |-> LET u == k IN IF u = 1 THEN x ELSE m1]\nNext == \\E nx \\in S : x' = nx /\\ (f' = [f EXCEPT ![1] = x'] \\/ f' = [k \\in 1..5000000 |-> LET u == k IN IF u = 1 THEN x' ELSE m1])\n====\n",
                sym_cfg,
                true,
                "15 states generated, 2 distinct states found",
            ),
            (
                "Iter17iMultiHopLambdaExceptBigCli",
                "---- MODULE Iter17iMultiHopLambdaExceptBigCli ----\nEXTENDS Integers, TLC\nCONSTANTS S, m1, m2\nVARIABLES x, f\nSym == Permutations(S)\nBaseOp(u, v) == IF u = 1 THEN v ELSE m2\nHop1(Op(_, _), a, b) == Op(a, b)\nHop2(Op(_, _), a, b) == LET L(u, w) == Hop1(Op, u, w) IN L(a, b)\nInit == x \\in S /\\ f = [k \\in 1..5000000 |-> Hop2(BaseOp, k, x)]\nNext == \\E nx \\in S : x' = nx /\\ (f' = [f EXCEPT ![1] = x'] \\/ f' = [k \\in 1..5000000 |-> Hop2(LAMBDA u, v : LET w == u + 0 IN BaseOp(w, v), k, x')])\n====\n",
                sym_two_cfg,
                true,
                "15 states generated, 2 distinct states found",
            ),
            (
                "Iter17iPrimedLetAliasInHelperBigCli",
                "---- MODULE Iter17iPrimedLetAliasInHelperBigCli ----\nEXTENDS Integers, TLC\nCONSTANTS S, m1\nVARIABLES x, f\nSym == Permutations(S)\nHelper(k, v) == LET u == k IN IF u = 1 THEN v ELSE m1\nInit == x \\in S /\\ f = [k \\in 1..5000000 |-> Helper(k, x)]\nNext == \\E nx \\in S : x' = nx /\\ (f' = [k \\in 1..5000000 |-> Helper(k, x')] \\/ f' = ([k \\in 1..5000000 |-> Helper(k, x)])')\n====\n",
                sym_cfg,
                true,
                "15 states generated, 2 distinct states found",
            ),
            (
                "Iter17iLetPrimeWrapperBigCli",
                "---- MODULE Iter17iLetPrimeWrapperBigCli ----\nEXTENDS Integers, TLC\nCONSTANTS S, m1\nVARIABLES x, f\nSym == Permutations(S)\nRECURSIVE R(_, _)\nR(k, v) == IF k <= 1 THEN v ELSE R(1, v)\nInit == x \\in S /\\ f = [k \\in 1..5000000 |-> LET a == R(k, x) IN a]\nNext == \\E nx \\in S : x' = nx /\\ (f' = [k \\in 1..5000000 |-> LET a == R(k, x') IN a] \\/ f' = ([k \\in 1..5000000 |-> LET a == R(k, x) IN a])')\n====\n",
                sym_cfg,
                true,
                "9 states generated, 1 distinct states found",
            ),
            (
                "Iter17iDeepDagBigCli",
                "---- MODULE Iter17iDeepDagBigCli ----\nEXTENDS Integers\nVARIABLES x, f\nInit == x \\in {1, 2} /\\ f = [k \\in 1..5000000 |-> LET x0 == k + 0 x1 == x0 + x0 x2 == x1 + x1 x3 == x2 + x2 x4 == x3 + x3 x5 == x4 + x4 x6 == x5 + x5 x7 == x6 + x6 x8 == x7 + x7 x9 == x8 + x8 x10 == x9 + x9 x11 == x10 + x10 x12 == x11 + x11 x13 == x12 + x12 x14 == x13 + x13 x15 == x14 + x14 x16 == x15 + x15 x17 == x16 + x16 x18 == x17 + x17 x19 == x18 + x18 x20 == x19 + x19 x21 == x20 + x20 x22 == x21 + x21 x23 == x22 + x22 x24 == x23 + x23 IN IF x24 = 0 THEN 1 ELSE 0]\nNext == \\E nx \\in {1, 2} : x' = nx /\\ UNCHANGED f\n====\n",
                plain_cfg,
                true,
                "6 states generated, 2 distinct states found",
            ),
            (
                "Iter17iDeepDagLetBigCli",
                "---- MODULE Iter17iDeepDagLetBigCli ----\nEXTENDS Integers\nVARIABLES x, f\nInit == x \\in {1, 2} /\\ f = [k \\in 1..5000000 |-> LET x0 == k x1 == x0 + x0 x2 == x1 + x1 x3 == x2 + x2 x4 == x3 + x3 x5 == x4 + x4 x6 == x5 + x5 x7 == x6 + x6 x8 == x7 + x7 x9 == x8 + x8 x10 == x9 + x9 x11 == x10 + x10 x12 == x11 + x11 x13 == x12 + x12 x14 == x13 + x13 x15 == x14 + x14 x16 == x15 + x15 x17 == x16 + x16 x18 == x17 + x17 x19 == x18 + x18 x20 == x19 + x19 x21 == x20 + x20 x22 == x21 + x21 x23 == x22 + x22 x24 == x23 + x23 x25 == x24 + x24 IN IF k = 1 THEN x ELSE x25]\nNext == \\E nx \\in {1, 2} : x' = nx /\\ (f' = [f EXCEPT ![1] = x'] \\/ f' = [k \\in 1..5000000 |-> LET x0 == k x1 == x0 + x0 x2 == x1 + x1 x3 == x2 + x2 x4 == x3 + x3 x5 == x4 + x4 x6 == x5 + x5 x7 == x6 + x6 x8 == x7 + x7 x9 == x8 + x8 x10 == x9 + x9 x11 == x10 + x10 x12 == x11 + x11 x13 == x12 + x12 x14 == x13 + x13 x15 == x14 + x14 x16 == x15 + x15 x17 == x16 + x16 x18 == x17 + x17 x19 == x18 + x18 x20 == x19 + x19 x21 == x20 + x20 x22 == x21 + x21 x23 == x22 + x22 x24 == x23 + x23 x25 == x24 + x24 IN IF k = 1 THEN x' ELSE x25])\n====\n",
                plain_cfg,
                true,
                "10 states generated, 2 distinct states found",
            ),
            (
                "Iter17iRecLetPrimeBigCli",
                "---- MODULE Iter17iRecLetPrimeBigCli ----\nEXTENDS Integers, TLC\nCONSTANTS S, m1\nVARIABLES x, f\nSym == Permutations(S)\nInit == x \\in S /\\ f = [k \\in 1..5000000 |-> LET RECURSIVE R(_, _) R(u, v) == IF u <= 1 THEN v ELSE R(1, v) IN R(k, x)]\nNext == \\E nx \\in S : x' = nx /\\ (f' = [k \\in 1..5000000 |-> LET RECURSIVE R(_, _) R(u, v) == IF u <= 1 THEN v ELSE R(1, v) IN R(k, x')] \\/ f' = ([k \\in 1..5000000 |-> LET RECURSIVE R(_, _) R(u, v) == IF u <= 1 THEN v ELSE R(1, v) IN R(k, x)])')\n====\n",
                sym_cfg,
                true,
                "9 states generated, 1 distinct states found",
            ),
            (
                "Iter17iRecHorizHoPrimeBigCli",
                "---- MODULE Iter17iRecHorizHoPrimeBigCli ----\nEXTENDS Integers, TLC\nCONSTANTS S, m1\nVARIABLES x, f\nSym == Permutations(S)\nRECURSIVE R(_, _, _)\nR(Op(_), k, v) == IF k <= 1 THEN Op(v) ELSE R(Op, 1, v)\nInit == x \\in S /\\ f = [k \\in 1..5000000 |-> R(LAMBDA z : z, k, x)]\nNext == \\E nx \\in S : x' = nx /\\ (f' = [k \\in 1..5000000 |-> R(LAMBDA z : z, k, x')] \\/ f' = ([k \\in 1..5000000 |-> R(LAMBDA z : z, k, x)])')\n====\n",
                sym_cfg,
                true,
                "9 states generated, 1 distinct states found",
            ),
            (
                "Iter17iFuncAppExceptSymBigCli",
                "---- MODULE Iter17iFuncAppExceptSymBigCli ----\nEXTENDS Integers, TLC\nCONSTANTS S, m1, m2\nVARIABLES x, f\nSym == Permutations(S)\nOuter(k, v) == LET a == IF k = 1 THEN v ELSE m2  v2 == [j \\in {1, 2} |-> IF j = 1 THEN a ELSE m1]  v3 == [v2 EXCEPT ![2] = m2] IN v3[1]\nInit == x \\in S /\\ f = [k \\in 1..5000000 |-> Outer(k, x)]\nNext == \\E nx \\in S : x' = nx /\\ (f' = [f EXCEPT ![1] = x'] \\/ f' = [k \\in 1..5000000 |-> Outer(k, x')])\n====\n",
                sym_two_cfg,
                true,
                "15 states generated, 2 distinct states found",
            ),
            (
                "Iter17iRecStateVarHelperBigCli",
                "---- MODULE Iter17iRecStateVarHelperBigCli ----\nEXTENDS Integers, TLC\nCONSTANTS S, m1\nVARIABLES x, f\nSym == Permutations(S)\nStateHelper == x\nRECURSIVE R(_)\nR(k) == IF k <= 1 THEN StateHelper ELSE R(1)\nInit == x \\in S /\\ f = [k \\in 1..5000000 |-> R(k)]\nNext == \\E nx \\in S : x' = nx /\\ (f' = ([k \\in 1..5000000 |-> R(k)])' \\/ f' = [k \\in 1..5000000 |-> StateHelper])\n====\n",
                sym_cfg,
                true,
                "15 states generated, 2 distinct states found",
            ),
            (
                "Iter17iRecSetPredStateHelperBigCli",
                "---- MODULE Iter17iRecSetPredStateHelperBigCli ----\nEXTENDS Integers, TLC\nCONSTANTS S, m1\nVARIABLES x, A\nSym == Permutations(S)\nStateHelper == x\nRECURSIVE R(_)\nR(k) == IF k <= 1 THEN StateHelper ELSE R(1)\nInit == x \\in S /\\ A = {k \\in 1..5000000 : (k = 1 /\\ R(k) = m1) \\/ k > 1}\nNext == \\E nx \\in S : x' = nx /\\ (A' = ({k \\in 1..5000000 : (k = 1 /\\ R(k) = m1) \\/ k > 1})' \\/ A' = {k \\in 1..5000000 : (k = 1 /\\ StateHelper = m1) \\/ k > 1})\n====\n",
                sym_cfg,
                true,
                "15 states generated, 2 distinct states found",
            ),
            (
                "Iter17iNonIntAddZeroNegCli",
                "---- MODULE Iter17iNonIntAddZeroNegCli ----\nEXTENDS Integers\nVARIABLES f\nInit == f = [k \\in {\"a\"} |-> LET u == k + 0 IN u]\nNext == UNCHANGED f\n====\n",
                plain_cfg,
                false,
                "",
            ),
        ];

        for &(name, src, cfg_src, expect_ok, expected_txt) in cases {
            let tla = spec_dir.join(format!("{name}.tla"));
            let cfg = spec_dir.join(format!("{name}.cfg"));
            fs::write(&tla, src).unwrap();
            fs::write(&cfg, cfg_src).unwrap();
            let cli_vec = vec![
                "-workers".to_owned(),
                "1".to_owned(),
                "-deadlock".to_owned(),
                "-config".to_owned(),
                cfg.to_string_lossy().into_owned(),
                tla.to_string_lossy().into_owned(),
            ];
            let hir_rc = super::run_check_mode(&hir_wrapper, &cli_vec);
            let aot_rc = super::run_check_mode(&aot_wrapper, &cli_vec);
            if expect_ok {
                assert_eq!(hir_rc, 0, "{name} HIR");
                assert_eq!(aot_rc, 0, "{name} AOT");
            } else {
                assert_ne!(hir_rc, 0, "{name} HIR must fail cleanly");
                assert_eq!(aot_rc, hir_rc, "{name} AOT must match HIR error exit code");
            }
            let bin = super::ensure_aot_binary(
                &spec_dir,
                name,
                &[],
                Some(&cache_dir),
                Some(&root),
                false,
            )
            .unwrap_or_else(|e| panic!("ensure_aot_binary({name}) failed: {}", e.into_message()));
            let out = Command::new(&bin)
                .args([
                    "-workers",
                    "1",
                    "-deadlock",
                    "-config",
                    &cfg.to_string_lossy(),
                    &tla.to_string_lossy(),
                ])
                .output()
                .unwrap();
            assert_eq!(out.status.code(), Some(hir_rc), "{name} bin exit");
            if !expected_txt.is_empty() {
                let stdout = String::from_utf8_lossy(&out.stdout);
                assert!(
                    stdout.contains(expected_txt),
                    "{name} expected `{expected_txt}` in AOT stdout, got:\n{stdout}"
                );
            }
        }
    }

    #[cfg(not(eistla_bazel))]
    #[test]
    #[allow(clippy::too_many_lines)]
    fn f6_iter17j_remediation_cli_aot_and_codegen_parity() {
        use std::{fs, process::Command};

        let manifest_dir = PathBuf::from(env!("CARGO_MANIFEST_DIR"));
        let root = manifest_dir
            .ancestors()
            .nth(2)
            .expect("workspace root")
            .to_path_buf();
        let tmp_guard = super::TempDirGuard::create("eistla_aot_f6_iter17j").expect("temp dir");
        let tmp = tmp_guard.path();
        let spec_dir = tmp.join("specs");
        let cache_dir = tmp.join("aot_cache");
        fs::create_dir_all(&spec_dir).unwrap();
        fs::create_dir_all(&cache_dir).unwrap();
        let hir_wrapper = super::WrapperFlags {
            aot: false,
            no_cache: false,
            cache_dir: None,
            eistla_root: None,
            modules: Vec::new(),
            extern_modules: Vec::new(),
        };
        let aot_wrapper = super::WrapperFlags {
            aot: true,
            no_cache: false,
            cache_dir: Some(cache_dir.clone()),
            eistla_root: Some(root.clone()),
            modules: Vec::new(),
            extern_modules: Vec::new(),
        };
        let sym_cfg = "CONSTANTS\n    S = {m1, m2, m3}\n    m1 = m1\nSYMMETRY Sym\nINIT Init\nNEXT Next\nCHECK_DEADLOCK FALSE\n";
        let plain_cfg = "INIT Init\nNEXT Next\nCHECK_DEADLOCK FALSE\n";
        let defs_a: String = std::iter::once("a0 == a".to_owned())
            .chain((1..25).map(|i| format!("a{i} == a{} + a{}", i - 1, i - 1)))
            .collect::<Vec<_>>()
            .join("\n    ");
        let defs_y: String = std::iter::once("y0 == 1".to_owned())
            .chain((1..25).map(|i| format!("y{i} == y{} + y{}", i - 1, i - 1)))
            .collect::<Vec<_>>()
            .join("\n    ");
        let diamond_src = format!(
            "---- MODULE Iter17jFastActDiamondBigCli ----\nEXTENDS Integers\nVARIABLES x, f\nInit == x = 1 /\\ f = {{k \\in 1..5000000 : k = 1}}\nNext == \\E a \\in {{1, 2}} :\n  LET {defs_a}\n  IN (x' = a /\\ f' = {{k \\in 1..5000000 : LET {defs_y} IN (k = 1 /\\ y24 > 0 /\\ a24 >= 0) \\/ (k = 2 /\\ x' = 1)}})\n====\n"
        );
        let cases: &[(&str, &str, &str, bool, &str)] = &[
            (
                "Iter17jWireExceptBigCli",
                "---- MODULE Iter17jWireExceptBigCli ----\nEXTENDS Integers\nVARIABLES x, f\nInit == x = 0 /\\ f = [[k \\in 1..5000000 |-> k] EXCEPT ![2][1] = 99]\nNext == x' = f[1] /\\ f' = f\n====\n",
                plain_cfg,
                false,
                "",
            ),
            (
                "Iter17jWireExceptFieldBigCli",
                "---- MODULE Iter17jWireExceptFieldBigCli ----\nEXTENDS Integers\nVARIABLES x, f\nInit == x = 0 /\\ f = [[k \\in 1..5000000 |-> k] EXCEPT !.foo = 99]\nNext == x' = f[1] /\\ f' = f\n====\n",
                plain_cfg,
                false,
                "",
            ),
            (
                "Iter17jBadExceptWireFoldBigCli",
                "---- MODULE Iter17jBadExceptWireFoldBigCli ----\nEXTENDS Integers\nVARIABLES x, f\nInit == x \\in {0, 1} /\\ f = [k \\in 1..5000000 |-> [[j \\in 1..5000000 |-> j] EXCEPT ![2][1] = 99][k]]\nNext == x' = 1 - x /\\ f' = [k \\in 1..5000000 |-> k]\n====\n",
                plain_cfg,
                true,
                "6 states generated, 4 distinct states found",
            ),
            (
                "Iter17jTotalHeteroWireBigCli",
                "---- MODULE Iter17jTotalHeteroWireBigCli ----\nEXTENDS Integers\nVARIABLES x, A\nInit == x = 0 /\\ A = {k \\in 1..5000000 : k = \"a\"}\nNext == x' = (IF 1 \\in A THEN 1 ELSE 0) /\\ A' = A\n====\n",
                plain_cfg,
                false,
                "",
            ),
            (
                "Iter17jTotalHeteroWire2BigCli",
                "---- MODULE Iter17jTotalHeteroWire2BigCli ----\nEXTENDS Integers\nVARIABLES x, A\nInit == x = 0 /\\ A = {k \\in 1..5000000 : (k = 1) \\/ (k = \"a\")}\nNext == x' = (IF 2 \\in A THEN 1 ELSE 0) /\\ A' = A\n====\n",
                plain_cfg,
                false,
                "",
            ),
            (
                "Iter17jLetOutsideBothPrimeBigCli",
                "---- MODULE Iter17jLetOutsideBothPrimeBigCli ----\nEXTENDS Integers, TLC\nCONSTANTS S, m1\nVARIABLES x, f\nSym == Permutations(S)\nInit == x \\in S /\\ f = [k \\in 1..5000000 |-> x]\nNext == \\E nx \\in S : x' = nx /\\ LET cur == x IN (f' = [k \\in 1..5000000 |-> IF k = 1 THEN (cur)' ELSE cur] \\/ f' = [k \\in 1..5000000 |-> IF k = 1 THEN x' ELSE x])\n====\n",
                sym_cfg,
                true,
                "15 states generated, 2 distinct states found",
            ),
            (
                "Iter17jRecLetGroupStateVarBigCli",
                "---- MODULE Iter17jRecLetGroupStateVarBigCli ----\nEXTENDS Integers, TLC\nCONSTANTS S, m1\nVARIABLES x, f\nSym == Permutations(S)\nInit == x \\in S /\\ f = [k \\in 1..5000000 |-> x]\nNext == \\E nx \\in S : x' = nx /\\ LET RECURSIVE A(_), B(_) A(n) == IF n <= 0 THEN x ELSE B(n - 1) B(n) == IF n <= 0 THEN x ELSE A(n - 1) IN (f' = [k \\in 1..5000000 |-> IF k = 1 THEN (A(1))' ELSE A(1)] \\/ f' = [k \\in 1..5000000 |-> IF k = 1 THEN x' ELSE x])\n====\n",
                sym_cfg,
                true,
                "15 states generated, 2 distinct states found",
            ),
            (
                "Iter17jFastActDiamondBigCli",
                &diamond_src,
                plain_cfg,
                true,
                "7 states generated, 3 distinct states found",
            ),
            (
                "Iter17jRec2StepSetPredUnchBigCli",
                "---- MODULE Iter17jRec2StepSetPredUnchBigCli ----\nEXTENDS Integers, TLC\nCONSTANTS S, m1\nVARIABLES x, A\nSym == Permutations(S)\nRECURSIVE R(_, _)\nR(k, v) == IF k <= 0 THEN v ELSE IF k = 1 THEN R(0, v) ELSE R(1, v)\nInit == x \\in S /\\ A = {k \\in 1..5000000 : (k = 1 /\\ R(2, x) = m1) \\/ k > 1}\nNext == \\E nx \\in S : x' = nx /\\ (A' = {k \\in 1..5000000 : (k = 1 /\\ R(2, x') = m1) \\/ k > 1} \\/ UNCHANGED A)\n====\n",
                sym_cfg,
                true,
                "15 states generated, 2 distinct states found",
            ),
            (
                "Iter17jRec6StepUnunfoldedBigCli",
                "---- MODULE Iter17jRec6StepUnunfoldedBigCli ----\nEXTENDS Integers, TLC\nCONSTANTS S, m1\nVARIABLES x, A\nSym == Permutations(S)\nRECURSIVE R(_, _)\nR(k, v) == IF k <= 0 THEN v ELSE R(k - 1, v)\nInit == x \\in S /\\ A = {k \\in 1..5000000 : (k = 1 /\\ R(6, x) = m1) \\/ k > 1}\nNext == \\E nx \\in S : x' = nx /\\ (A' = {k \\in 1..5000000 : (k = 1 /\\ R(6, x') = m1) \\/ k > 1} \\/ UNCHANGED A)\n====\n",
                sym_cfg,
                true,
                "15 states generated, 2 distinct states found",
            ),
        ];

        for &(name, src, cfg_src, expect_ok, expected_txt) in cases {
            let tla = spec_dir.join(format!("{name}.tla"));
            let cfg = spec_dir.join(format!("{name}.cfg"));
            fs::write(&tla, src).unwrap();
            fs::write(&cfg, cfg_src).unwrap();
            let cli_vec = vec![
                "-workers".to_owned(),
                "1".to_owned(),
                "-deadlock".to_owned(),
                "-config".to_owned(),
                cfg.to_string_lossy().into_owned(),
                tla.to_string_lossy().into_owned(),
            ];
            let hir_rc = super::run_check_mode(&hir_wrapper, &cli_vec);
            let aot_rc = super::run_check_mode(&aot_wrapper, &cli_vec);
            if expect_ok {
                assert_eq!(hir_rc, 0, "{name} HIR");
                assert_eq!(aot_rc, 0, "{name} AOT");
            } else {
                assert_ne!(hir_rc, 0, "{name} HIR must fail cleanly");
                assert_eq!(aot_rc, hir_rc, "{name} AOT must match HIR error exit code");
            }
            let bin = super::ensure_aot_binary(
                &spec_dir,
                name,
                &[],
                Some(&cache_dir),
                Some(&root),
                false,
            )
            .unwrap_or_else(|e| panic!("ensure_aot_binary({name}) failed: {}", e.into_message()));
            let out = Command::new(&bin)
                .args([
                    "-workers",
                    "1",
                    "-deadlock",
                    "-config",
                    &cfg.to_string_lossy(),
                    &tla.to_string_lossy(),
                ])
                .output()
                .unwrap();
            assert_eq!(out.status.code(), Some(hir_rc), "{name} bin exit");
            if !expected_txt.is_empty() {
                let stdout = String::from_utf8_lossy(&out.stdout);
                assert!(
                    stdout.contains(expected_txt),
                    "{name} expected `{expected_txt}` in AOT stdout, got:\n{stdout}"
                );
            }
        }
    }

    #[cfg(not(eistla_bazel))]
    #[test]
    #[allow(clippy::too_many_lines)]
    fn f6_iter17k_remediation_cli_aot_and_codegen_parity() {
        use std::{fs, process::Command};

        let manifest_dir = PathBuf::from(env!("CARGO_MANIFEST_DIR"));
        let root = manifest_dir
            .ancestors()
            .nth(2)
            .expect("workspace root")
            .to_path_buf();
        let tmp_guard = super::TempDirGuard::create("eistla_aot_f6_iter17k").expect("temp dir");
        let tmp = tmp_guard.path();
        let spec_dir = tmp.join("specs");
        let cache_dir = tmp.join("aot_cache");
        fs::create_dir_all(&spec_dir).unwrap();
        fs::create_dir_all(&cache_dir).unwrap();
        let hir_wrapper = super::WrapperFlags {
            aot: false,
            no_cache: false,
            cache_dir: None,
            eistla_root: None,
            modules: Vec::new(),
            extern_modules: Vec::new(),
        };
        let aot_wrapper = super::WrapperFlags {
            aot: true,
            no_cache: false,
            cache_dir: Some(cache_dir.clone()),
            eistla_root: Some(root.clone()),
            modules: Vec::new(),
            extern_modules: Vec::new(),
        };
        let sym_cfg = "CONSTANTS\n    S = {m1, m2, m3}\n    m1 = m1\nSYMMETRY Sym\nINIT Init\nNEXT Next\nCHECK_DEADLOCK FALSE\n";
        let plain_cfg = "INIT Init\nNEXT Next\nCHECK_DEADLOCK FALSE\n";

        let state_defs: String = std::iter::once("a0 == x".to_owned())
            .chain((1..30).map(|i| format!("a{i} == (a{0} + a{0}) % 997", i - 1)))
            .collect::<Vec<_>>()
            .join(" ");
        let state_diam_src = format!(
            "---- MODULE Iter17kStateDiamond30Cli ----\nEXTENDS Integers\nVARIABLES x, f\nInit == x = 1 /\\ f = {{k \\in 1..5000000 : k = 1}}\nNext == \\E a \\in {{1, 2}} :\n  LET {state_defs}\n  IN x' = a /\\ f' = {{k \\in 1..5000000 : (k = 1 /\\ a29 >= 0) \\/ (k = 2 /\\ x' = 1)}}\n====\n"
        );
        let mod75_defs: String = std::iter::once("y0 == 1".to_owned())
            .chain((1..75).map(|i| format!("y{i} == (y{0} + y{0}) % 997", i - 1)))
            .collect::<Vec<_>>()
            .join(" ");
        let mod75_src = format!(
            "---- MODULE Iter17kModDiamond75Cli ----\nEXTENDS Integers\nVARIABLES x, f\nInit == x = 1 /\\ f = {{k \\in 1..5000000 : k = 1}}\nNext == \\E a \\in {{1, 2}} :\n  x' = a /\\ f' = {{k \\in 1..5000000 : LET {mod75_defs} IN (k = 1 /\\ y74 >= 0) \\/ (k = 2 /\\ x' = 1)}}\n====\n"
        );
        let outer75_defs: String = std::iter::once("a0 == a".to_owned())
            .chain((1..75).map(|i| format!("a{i} == (a{0} + a{0}) % 997", i - 1)))
            .collect::<Vec<_>>()
            .join(" ");
        let outer75_src = format!(
            "---- MODULE Iter17kOuterDiamond75Cli ----\nEXTENDS Integers\nVARIABLES x, f\nInit == x = 1 /\\ f = {{k \\in 1..5000000 : k = 1}}\nNext == \\E a \\in {{1, 2}} :\n  LET {outer75_defs}\n  IN x' = a /\\ f' = {{k \\in 1..5000000 : (k = 1 /\\ a74 >= 0) \\/ (k = 2 /\\ x' = 1)}}\n====\n"
        );
        let fib75_defs: String = std::iter::once("a0 == x a1 == a".to_owned())
            .chain((2..75).map(|i| format!("a{i} == (a{0} + a{1}) % 997", i - 1, i - 2)))
            .collect::<Vec<_>>()
            .join(" ");
        let fib75_src = format!(
            "---- MODULE Iter17kFibDiamond75Cli ----\nEXTENDS Integers\nVARIABLES x, f\nInit == x = 1 /\\ f = {{k \\in 1..5000000 : k = 1}}\nNext == \\E a \\in {{1, 2}} :\n  LET {fib75_defs}\n  IN x' = a /\\ f' = {{k \\in 1..5000000 : (k = 1 /\\ a74 >= 0) \\/ (k = 2 /\\ x' = 1)}}\n====\n"
        );

        let cases: &[(&str, &str, &str, i32, &str)] = &[
            (
                "Iter17kProbeAExceptAtErrCli",
                "---- MODULE Iter17kProbeAExceptAtErrCli ----\nEXTENDS Integers\nVARIABLES x, f\nInit == x = 4 /\\ f = [k \\in 1..5000000 |-> LET v2 == [j \\in 1..5000000 |-> IF j = 2 THEN (1 \\div 0) ELSE k] v3 == [v2 EXCEPT ![2] = @] IN v3[1]]\nNext == x' = f[1] /\\ f' = f\n====\n",
                plain_cfg,
                255,
                "",
            ),
            (
                "Iter17kProbeA2ExceptAtTypeErrCli",
                "---- MODULE Iter17kProbeA2ExceptAtTypeErrCli ----\nEXTENDS Integers\nVARIABLES x, f\nInit == x = 4 /\\ f = [k \\in 1..5000000 |-> LET v2 == [j \\in 1..5000000 |-> IF j = 2 THEN (k = \"a\") ELSE k] v3 == [v2 EXCEPT ![2] = @] IN v3[1]]\nNext == x' = f[1] /\\ f' = f\n====\n",
                plain_cfg,
                75,
                "",
            ),
            (
                "Iter17kExceptConstOnErrBaseCli",
                "---- MODULE Iter17kExceptConstOnErrBaseCli ----\nEXTENDS Integers\nVARIABLES x, f\nInit == x = 4 /\\ f = [k \\in 1..5000000 |-> LET v2 == [j \\in 1..5000000 |-> IF j = 2 THEN (k = \"a\") ELSE k] v3 == [v2 EXCEPT ![2] = 99] IN v3[1]]\nNext == x' = f[1] /\\ f' = f\n====\n",
                plain_cfg,
                75,
                "",
            ),
            (
                "Iter17kStateDiamond30Cli",
                &state_diam_src,
                plain_cfg,
                0,
                "7 states generated, 3 distinct states found",
            ),
            (
                "Iter17kModDiamond75Cli",
                &mod75_src,
                plain_cfg,
                0,
                "7 states generated, 3 distinct states found",
            ),
            (
                "Iter17kOuterDiamond75Cli",
                &outer75_src,
                plain_cfg,
                0,
                "7 states generated, 3 distinct states found",
            ),
            (
                "Iter17kFibDiamond75Cli",
                &fib75_src,
                plain_cfg,
                0,
                "7 states generated, 3 distinct states found",
            ),
            (
                "Iter17kAtomEqBadBigCli",
                "---- MODULE Iter17kAtomEqBadBigCli ----\nEXTENDS Integers, TLC\nCONSTANTS S, m1\nVARIABLES x, A\nSym == Permutations(S)\nInit == x \\in S /\\ A = {k \\in 1..5000000 : (k = 1) \\/ (k = m1)}\nNext == x' = x /\\ (IF 2 \\in A THEN A' = A ELSE A' = A)\n====\n",
                sym_cfg,
                0,
                "4 states generated, 1 distinct states found",
            ),
            (
                "Iter17kRecLetGroupDeep6Cli",
                "---- MODULE Iter17kRecLetGroupDeep6Cli ----\nEXTENDS Integers, TLC\nCONSTANTS S, m1\nVARIABLES x, f, A\nSym == Permutations(S)\nInit == x \\in S /\\ f = [k \\in 1..5000000 |-> x] /\\ A = {k \\in 1..5000000 : (k = 1 /\\ x = m1) \\/ k > 1}\nNext == \\E nx \\in S : x' = nx /\\ LET x_alias == x  RECURSIVE P(_), Q(_)  P(n) == IF n <= 0 THEN x_alias ELSE Q(n - 1)  Q(n) == IF n <= 0 THEN x_alias ELSE P(n - 1) IN (f' = [f EXCEPT ![1] = (P(6))'] /\\ A' = {k \\in 1..5000000 : (k = 1 /\\ (P(6))' = m1) \\/ k > 1}) \\/ UNCHANGED <<f, A>>\n====\n",
                sym_cfg,
                0,
                "63 states generated, 10 distinct states found",
            ),
            (
                "Iter17kRecLetGroupDeep20Cli",
                "---- MODULE Iter17kRecLetGroupDeep20Cli ----\nEXTENDS Integers, TLC\nCONSTANTS S, m1\nVARIABLES x, f, A\nSym == Permutations(S)\nInit == x \\in S /\\ f = [k \\in 1..5000000 |-> x] /\\ A = {k \\in 1..5000000 : (k = 1 /\\ x = m1) \\/ k > 1}\nNext == \\E nx \\in S : x' = nx /\\ LET x_alias == x  RECURSIVE P(_), Q(_)  P(n) == IF n <= 0 THEN x_alias ELSE Q(n - 1)  Q(n) == IF n <= 0 THEN x_alias ELSE P(n - 1) IN (f' = [f EXCEPT ![1] = (P(20))'] /\\ A' = {k \\in 1..5000000 : (k = 1 /\\ (P(20))' = m1) \\/ k > 1}) \\/ UNCHANGED <<f, A>>\n====\n",
                sym_cfg,
                0,
                "63 states generated, 10 distinct states found",
            ),
        ];

        for &(name, src, cfg_src, exp_rc, expected_txt) in cases {
            let tla = spec_dir.join(format!("{name}.tla"));
            let cfg = spec_dir.join(format!("{name}.cfg"));
            fs::write(&tla, src).unwrap();
            fs::write(&cfg, cfg_src).unwrap();
            let cli_vec = vec![
                "-workers".to_owned(),
                "1".to_owned(),
                "-deadlock".to_owned(),
                "-config".to_owned(),
                cfg.to_string_lossy().into_owned(),
                tla.to_string_lossy().into_owned(),
            ];
            let hir_rc = super::run_check_mode(&hir_wrapper, &cli_vec);
            let aot_rc = super::run_check_mode(&aot_wrapper, &cli_vec);
            assert_eq!(hir_rc, exp_rc, "{name} HIR expected {exp_rc}");
            assert_eq!(aot_rc, exp_rc, "{name} AOT expected {exp_rc}");
            let bin = super::ensure_aot_binary(
                &spec_dir,
                name,
                &[],
                Some(&cache_dir),
                Some(&root),
                false,
            )
            .unwrap_or_else(|e| panic!("ensure_aot_binary({name}) failed: {}", e.into_message()));
            let out = Command::new(&bin)
                .args([
                    "-workers",
                    "1",
                    "-deadlock",
                    "-config",
                    &cfg.to_string_lossy(),
                    &tla.to_string_lossy(),
                ])
                .output()
                .unwrap();
            assert_eq!(out.status.code(), Some(exp_rc), "{name} bin exit");
            if !expected_txt.is_empty() {
                let stdout = String::from_utf8_lossy(&out.stdout);
                assert!(
                    stdout.contains(expected_txt),
                    "{name} expected `{expected_txt}` in AOT stdout, got:\n{stdout}"
                );
            }
        }
    }

    #[cfg(not(eistla_bazel))]
    #[test]
    #[allow(clippy::too_many_lines)]
    fn f6_iter17l_remediation_cli_aot_and_checkpoint_parity() {
        use std::{fs, process::Command};

        let manifest_dir = PathBuf::from(env!("CARGO_MANIFEST_DIR"));
        let root = manifest_dir
            .ancestors()
            .nth(2)
            .expect("workspace root")
            .to_path_buf();
        let tmp_guard = super::TempDirGuard::create("eistla_aot_f6_iter17l").expect("temp dir");
        let tmp = tmp_guard.path();
        let spec_dir = tmp.join("specs");
        let cache_dir = tmp.join("aot_cache");
        let meta_hir = tmp.join("meta_hir");
        let meta_aot = tmp.join("meta_aot");
        fs::create_dir_all(&spec_dir).unwrap();
        fs::create_dir_all(&cache_dir).unwrap();
        fs::create_dir_all(&meta_hir).unwrap();
        fs::create_dir_all(&meta_aot).unwrap();
        let hir_wrapper = super::WrapperFlags {
            aot: false,
            no_cache: false,
            cache_dir: None,
            eistla_root: None,
            modules: Vec::new(),
            extern_modules: Vec::new(),
        };
        let aot_wrapper = super::WrapperFlags {
            aot: true,
            no_cache: false,
            cache_dir: Some(cache_dir.clone()),
            eistla_root: Some(root.clone()),
            modules: Vec::new(),
            extern_modules: Vec::new(),
        };

        let plain_cfg = "INIT Init\nNEXT Next\nCHECK_DEADLOCK FALSE\n";
        let sym_cfg = "CONSTANTS\n    S = {m1, m2, m3}\n    m1 = m1\nSYMMETRY Sym\nINIT Init\nNEXT Next\nCHECK_DEADLOCK FALSE\n";

        let defs30: String = std::iter::once("a0 == x".to_owned())
            .chain((1..30).map(|i| format!("a{i} == (a{0} + a{0}) % 997", i - 1)))
            .collect::<Vec<_>>()
            .join(" ");
        let defs25_mixed: String = std::iter::once("a0 == x + y'".to_owned())
            .chain((1..25).map(|i| format!("a{i} == (a{0} + a{0}) % 997", i - 1)))
            .collect::<Vec<_>>()
            .join(" ");
        let defs75_fib: String = std::iter::once("a0 == x a1 == a".to_owned())
            .chain((2..75).map(|i| format!("a{i} == (a{0} + a{1}) % 997", i - 1, i - 2)))
            .collect::<Vec<_>>()
            .join(" ");

        let diam_pure_src = format!(
            "---- MODULE Iter17lDiamPureCli ----\nEXTENDS Integers\nVARIABLE x\nInit == x = 0\nNext == x' \\in {{1, 2}} /\\ (LET {defs30} IN a29 >= 0)'\n====\n"
        );
        let diam_en_src = format!(
            "---- MODULE Iter17lDiamEnCli ----\nEXTENDS Integers\nVARIABLE x\nInit == x = 0\nNext == x' \\in {{1, 2}} /\\ ENABLED (x' \\in {{1, 2}} /\\ LET {defs30} IN a29 >= 0 /\\ (a29)' >= 0)\n====\n"
        );
        let mixed_bf_src = format!(
            "---- MODULE Iter17lMixedBfCli ----\nEXTENDS Integers\nVARIABLES x, y, f\nInit == x = 1 /\\ y = 1 /\\ f = {{k \\in 1..5000000 : k = 1}}\nNext == LET {defs25_mixed} IN ((y' = 2 /\\ x' = 1 + (a24 % 5) /\\ f' = f) \\/ (y' = 3 /\\ x' = 1 + (a24 % 5) /\\ f' = f))\n====\n"
        );
        let dual_sf_src = format!(
            "---- MODULE Iter17lDualSfCli ----\nEXTENDS Integers\nVARIABLES x, f\nInit == x = 1 /\\ f = {{k \\in 1..5000000 : k = 1}}\nNext == x' \\in {{1, 2}} /\\ LET {defs30} IN f' = {{k \\in 1..5000000 : (k = 1 /\\ a29 >= 0 /\\ (a29)' >= 0) \\/ (k = 2 /\\ x' = 1)}}\n====\n"
        );
        let fib75_src = format!(
            "---- MODULE Iter17lFib75ChkCli ----\nEXTENDS Integers\nVARIABLES x, f\nInit == x = 1 /\\ f = {{k \\in 1..5000000 : k = 1}}\nNext == \\E a \\in {{1, 2}} :\n  LET {defs75_fib}\n  IN x' = a /\\ f' = {{k \\in 1..5000000 : (k = 1 /\\ a74 >= 0) \\/ (k = 2 /\\ x' = 1)}}\n====\n"
        );

        let cases: &[(&str, &str, &str, i32, &str)] = &[
            (
                "Iter17lLetPrimeOrCli",
                "---- MODULE Iter17lLetPrimeOrCli ----\nEXTENDS Integers\nVARIABLE x\nInit == x = 0\nNext == LET B == x' = 1 \\/ x' = 2 IN B\n====\n",
                plain_cfg,
                0,
                "7 states generated, 3 distinct states found",
            ),
            (
                "Iter17lOpArgPrimeOrCli",
                "---- MODULE Iter17lOpArgPrimeOrCli ----\nEXTENDS Integers\nVARIABLES x, y\nOp(a) == (x' = 1 /\\ a' = 1) \\/ (x' = 2 /\\ a' = 2)\nInit == x = 0 /\\ y = 0\nNext == Op(y)\n====\n",
                plain_cfg,
                0,
                "7 states generated, 3 distinct states found",
            ),
            (
                "Iter17lActionComposeCli",
                "---- MODULE Iter17lActionComposeCli ----\nEXTENDS Integers\nVARIABLE x\nInit == x = 0\nNext == LET B == (x' = x + 1 \\/ x' = x + 2) IN (x < 3 /\\ x' = x + 1) \\cdot B\n====\n",
                plain_cfg,
                0,
                "5 states generated, 5 distinct states found",
            ),
            (
                "Iter17lDiamPureCli",
                &diam_pure_src,
                plain_cfg,
                0,
                "7 states generated, 3 distinct states found",
            ),
            (
                "Iter17lDiamEnCli",
                &diam_en_src,
                plain_cfg,
                0,
                "7 states generated, 3 distinct states found",
            ),
            (
                "Iter17lMixedBfCli",
                &mixed_bf_src,
                plain_cfg,
                0,
                "13 states generated, 6 distinct states found",
            ),
            (
                "Iter17lDualSfCli",
                &dual_sf_src,
                plain_cfg,
                0,
                "7 states generated, 3 distinct states found",
            ),
            (
                "Iter17lTupleKBigCli",
                "---- MODULE Iter17lTupleKBigCli ----\nEXTENDS Integers, TLC\nCONSTANTS S, m1\nVARIABLES x, A\nSym == Permutations(S)\nInit == x \\in S /\\ A = {k \\in 1..5000000 : (k = 1) \\/ (m1 = <<k, k + 1>>)}\nNext == x' = x /\\ IF 2 \\in A THEN A' = A ELSE A' = A\n====\n",
                sym_cfg,
                0,
                "4 states generated, 1 distinct states found",
            ),
            (
                "Iter17lAtomEqTupleErrCli",
                "---- MODULE Iter17lAtomEqTupleErrCli ----\nEXTENDS Integers, TLC\nCONSTANTS S, m1\nVARIABLES x, A\nSym == Permutations(S)\nInit == x \\in S /\\ A = {k \\in 1..5 : (k = 1) \\/ (m1 = <<1 \\div 0, 1>>)}\nNext == x' = x /\\ IF 2 \\in A THEN A' = A ELSE A' = A\n====\n",
                sym_cfg,
                75,
                "",
            ),
            (
                "Iter17lRecBvBigCli",
                "---- MODULE Iter17lRecBvBigCli ----\nEXTENDS Integers, TLC\nCONSTANTS S, m1\nVARIABLES x, f, A\nSym == Permutations(S)\nInit == x \\in S /\\ f = [k \\in 1..5000000 |-> x] /\\ A = {k \\in 1..5000000 : (k = 1 /\\ x = m1) \\/ k > 1}\nNext == \\E nx \\in S : x' = nx /\\ (LET x_alias == x  RECURSIVE P(_), Q(_), R(_), T(_)  P(n) == IF n <= 0 THEN 0 ELSE 1 + Q(n - 1)  Q(n) == IF n <= 0 THEN 0 ELSE 1 + P(n - 1)  R(n) == IF n <= 0 THEN x_alias ELSE T(n - 1)  T(n) == IF n <= 0 THEN x_alias ELSE R(n - 1) IN (f' = [f EXCEPT ![1] = (R(20))'] /\\ A' = {k \\in 1..5000000 : (k = 1 /\\ P(k + 29) = 30 /\\ (R(k + 19))' = m1) \\/ k > 1}) \\/ UNCHANGED <<f, A>>)\n====\n",
                sym_cfg,
                0,
                "63 states generated, 10 distinct states found",
            ),
        ];

        for &(name, src, cfg_src, exp_rc, expected_txt) in cases {
            let tla = spec_dir.join(format!("{name}.tla"));
            let cfg = spec_dir.join(format!("{name}.cfg"));
            fs::write(&tla, src).unwrap();
            fs::write(&cfg, cfg_src).unwrap();
            let cli_vec = vec![
                "-workers".to_owned(),
                "1".to_owned(),
                "-deadlock".to_owned(),
                "-config".to_owned(),
                cfg.to_string_lossy().into_owned(),
                tla.to_string_lossy().into_owned(),
            ];
            let hir_rc = super::run_check_mode(&hir_wrapper, &cli_vec);
            let aot_rc = super::run_check_mode(&aot_wrapper, &cli_vec);
            assert_eq!(hir_rc, exp_rc, "{name} HIR expected {exp_rc}");
            assert_eq!(aot_rc, exp_rc, "{name} AOT expected {exp_rc}");
            let bin = super::ensure_aot_binary(
                &spec_dir,
                name,
                &[],
                Some(&cache_dir),
                Some(&root),
                false,
            )
            .unwrap_or_else(|e| panic!("ensure_aot_binary({name}) failed: {}", e.into_message()));
            let out = Command::new(&bin)
                .args([
                    "-workers",
                    "1",
                    "-deadlock",
                    "-config",
                    &cfg.to_string_lossy(),
                    &tla.to_string_lossy(),
                ])
                .output()
                .unwrap();
            assert_eq!(out.status.code(), Some(exp_rc), "{name} bin exit");
            if !expected_txt.is_empty() {
                let stdout = String::from_utf8_lossy(&out.stdout);
                assert!(
                    stdout.contains(expected_txt),
                    "{name} expected `{expected_txt}` in AOT stdout, got:\n{stdout}"
                );
            }
        }

        // Verify `-checkpoint 0` on FibDiamond75Big skips huge LazySet enumeration (< 2s) in both HIR and AOT.
        let fib_tla = spec_dir.join("Iter17lFib75ChkCli.tla");
        let fib_cfg = spec_dir.join("Iter17lFib75ChkCli.cfg");
        fs::write(&fib_tla, &fib75_src).unwrap();
        fs::write(&fib_cfg, plain_cfg).unwrap();
        let chk_hir_vec = vec![
            "-workers".to_owned(),
            "1".to_owned(),
            "-deadlock".to_owned(),
            "-checkpoint".to_owned(),
            "0".to_owned(),
            "-metadir".to_owned(),
            meta_hir.to_string_lossy().into_owned(),
            "-config".to_owned(),
            fib_cfg.to_string_lossy().into_owned(),
            fib_tla.to_string_lossy().into_owned(),
        ];
        assert_eq!(super::run_check_mode(&hir_wrapper, &chk_hir_vec), 0);
        let fib_bin = super::ensure_aot_binary(
            &spec_dir,
            "Iter17lFib75ChkCli",
            &[],
            Some(&cache_dir),
            Some(&root),
            false,
        )
        .unwrap_or_else(|e| panic!("ensure_aot_binary(Fib75Chk) failed: {}", e.into_message()));
        let fib_out = Command::new(&fib_bin)
            .args([
                "-workers",
                "1",
                "-deadlock",
                "-checkpoint",
                "0",
                "-metadir",
                &meta_aot.to_string_lossy(),
                "-config",
                &fib_cfg.to_string_lossy(),
                &fib_tla.to_string_lossy(),
            ])
            .output()
            .unwrap();
        assert_eq!(fib_out.status.code(), Some(0));
        let fib_stdout = String::from_utf8_lossy(&fib_out.stdout);
        assert!(
            fib_stdout.contains("7 states generated, 3 distinct states found"),
            "Fib75 -checkpoint 0 AOT stdout:\n{fib_stdout}"
        );
    }

    #[cfg(not(eistla_bazel))]
    #[test]
    #[allow(clippy::too_many_lines)]
    fn f6_iter17m_remediation_cli_aot_parity() {
        use std::{fs, process::Command};

        let manifest_dir = PathBuf::from(env!("CARGO_MANIFEST_DIR"));
        let root = manifest_dir
            .ancestors()
            .nth(2)
            .expect("workspace root")
            .to_path_buf();
        let tmp_guard = super::TempDirGuard::create("eistla_aot_f6_iter17m").expect("temp dir");
        let tmp = tmp_guard.path();
        let spec_dir = tmp.join("specs");
        let cache_dir = tmp.join("aot_cache");
        fs::create_dir_all(&spec_dir).unwrap();
        fs::create_dir_all(&cache_dir).unwrap();

        let hir_wrapper = super::WrapperFlags {
            aot: false,
            no_cache: false,
            cache_dir: None,
            eistla_root: None,
            modules: Vec::new(),
            extern_modules: Vec::new(),
        };
        let aot_wrapper = super::WrapperFlags {
            aot: true,
            no_cache: false,
            cache_dir: Some(cache_dir.clone()),
            eistla_root: Some(root.clone()),
            modules: Vec::new(),
            extern_modules: Vec::new(),
        };
        let plain_cfg = "INIT Init\nNEXT Next\nCHECK_DEADLOCK FALSE\n";
        let sym_cfg = "CONSTANTS\n    S = {m1, m2, m3}\n    m1 = m1\nSYMMETRY Sym\nINIT Init\nNEXT Next\nCHECK_DEADLOCK FALSE\n";

        let defs25: String = std::iter::once("a0 == x".to_owned())
            .chain((1..25).map(|i| format!("a{i} == (a{0} + a{0}) % 997", i - 1)))
            .collect::<Vec<_>>()
            .join(" ");
        let diam_en_sf_src = format!(
            "---- MODULE Iter17mDiamEnSF25Cli ----\nEXTENDS Integers\nVARIABLES x, f\nInit == x = 1 /\\ f = {{k \\in 1..5000000 : k = 1}}\nNext == x' \\in {{1, 2}} /\\ f' = {{k \\in 1..5000000 : (k = 1 /\\ ENABLED (x' \\in {{1, 2}} /\\ LET {defs25} IN a24 >= 0 /\\ (a24)' >= 0)) \\/ (k = 2 /\\ x' = 1)}}\n====\n"
        );

        let cases: &[(&str, &str, &str, i32, &str)] = &[
            (
                "Iter17mBumpRestoreUafCli",
                "---- MODULE Iter17mBumpRestoreUafCli ----\nEXTENDS Integers\nVARIABLE x\nInit == x = 0\nApply(F(_), arg) == F(arg)\nNext == LET big == [k \\in 1..40 |-> k + 9] IN Apply(LAMBDA arg : \\E i \\in {1, 2} : (i = 1 /\\ arg[1] = 10 /\\ x' = 99 /\\ FALSE) \\/ (i = 2 /\\ LET tmp == [k \\in 1..40 |-> 777] IN tmp[1] = 777 /\\ arg[1] = 10 /\\ x' = arg[20]), big)\n====\n",
                plain_cfg,
                0,
                "3 states generated, 2 distinct states found",
            ),
            (
                "Iter17mAcCurPrimeCli",
                "---- MODULE Iter17mAcCurPrimeCli ----\nEXTENDS Integers\nVARIABLE x\nInit == x = 0\nNext == LET t == x IN (x < 2 /\\ x' = x + 1) \\cdot (x' = x + 1 /\\ t' = x' /\\ t = x)\n====\n",
                plain_cfg,
                0,
                "2 states generated, 2 distinct states found",
            ),
            (
                "Iter17mAcMidCurCli",
                "---- MODULE Iter17mAcMidCurCli ----\nEXTENDS Integers\nVARIABLE x\nInit == x = 0\nNext == LET t == x + 1 IN (x < 2 /\\ x' = x + 1) \\cdot (x' = 2 /\\ t = 2)\n====\n",
                plain_cfg,
                0,
                "2 states generated, 2 distinct states found",
            ),
            (
                "Iter17mAcEvalBoolCli",
                "---- MODULE Iter17mAcEvalBoolCli ----\nEXTENDS Integers\nVARIABLE x\nInit == x = 0\nNext == x' = 2 /\\ IF (LET t == x IN (x < 2 /\\ x' = x + 1) \\cdot (x' = 2 /\\ t' = 2 /\\ t = 1)) THEN TRUE ELSE FALSE\n====\n",
                plain_cfg,
                0,
                "2 states generated, 2 distinct states found",
            ),
            (
                "Iter17mOpArgAcCli",
                "---- MODULE Iter17mOpArgAcCli ----\nEXTENDS Integers\nVARIABLE x\nInit == x = 0\nOp(a) == (x < 2 /\\ x' = x + 1) \\cdot (x' = 2 /\\ a' = 2)\nNext == Op(x)\n====\n",
                plain_cfg,
                0,
                "2 states generated, 2 distinct states found",
            ),
            (
                "Iter17mOpArgExprAcCli",
                "---- MODULE Iter17mOpArgExprAcCli ----\nEXTENDS Integers\nVARIABLE x\nInit == x = 0\nOp(a, b) == (x < 2 /\\ x' = x + 1) \\cdot (x' = 2 /\\ a = 2 /\\ b)\nNext == LET t == x + 1 IN Op(t, x = 1)\n====\n",
                plain_cfg,
                0,
                "2 states generated, 2 distinct states found",
            ),
            (
                "Iter17mEnAcLetCli",
                "---- MODULE Iter17mEnAcLetCli ----\nEXTENDS Integers\nVARIABLE x\nInit == x = 0\nNext == x < 2 /\\ LET t == x IN IF ENABLED ((x < 2 /\\ x' = x + 1) \\cdot (x' = 2 /\\ t' = 2 /\\ t = 1)) THEN x' = x + 1 ELSE x' = x\n====\n",
                plain_cfg,
                0,
                "3 states generated, 2 distinct states found",
            ),
            (
                "Iter17mDiamEnSF25Cli",
                &diam_en_sf_src,
                plain_cfg,
                0,
                "7 states generated, 3 distinct states found",
            ),
            (
                "Iter17mRecBvOrNegBigCli",
                "---- MODULE Iter17mRecBvOrNegBigCli ----\nEXTENDS Integers, TLC\nCONSTANTS S, m1\nVARIABLES x, A\nSym == Permutations(S)\nInit == x \\in S /\\ A = {k \\in 1..5000000 : (k = 1 /\\ x = m1) \\/ k > 1}\nNext == \\E nx \\in S : x' = nx /\\ (LET x_alias == x  RECURSIVE P(_), Q(_), R(_), T(_)  P(n) == IF n <= 0 THEN 0 ELSE 1 + Q(n - 1)  Q(n) == IF n <= 0 THEN 0 ELSE 1 + P(n - 1)  R(n) == IF n <= 0 THEN x_alias ELSE T(n - 1)  T(n) == IF n <= 0 THEN x_alias ELSE R(n - 1) IN A' = {k \\in 1..5000000 : k /= 1 \\/ (P(k + 29) = 30 /\\ (R(k + 19))' = m1)})\n====\n",
                sym_cfg,
                0,
                "9 states generated, 2 distinct states found",
            ),
            (
                "Iter17mRecBvIfBigCli",
                "---- MODULE Iter17mRecBvIfBigCli ----\nEXTENDS Integers, TLC\nCONSTANTS S, m1\nVARIABLES x, A\nSym == Permutations(S)\nInit == x \\in S /\\ A = {k \\in 1..5000000 : (k = 1 /\\ x = m1) \\/ k > 1}\nNext == \\E nx \\in S : x' = nx /\\ (LET x_alias == x  RECURSIVE P(_), Q(_), R(_), T(_)  P(n) == IF n <= 0 THEN 0 ELSE 1 + Q(n - 1)  Q(n) == IF n <= 0 THEN 0 ELSE 1 + P(n - 1)  R(n) == IF n <= 0 THEN x_alias ELSE T(n - 1)  T(n) == IF n <= 0 THEN x_alias ELSE R(n - 1) IN A' = {k \\in 1..5000000 : IF k = 2 THEN (P(k + 29) = 30 /\\ (R(k + 19))' = m1) ELSE TRUE})\n====\n",
                sym_cfg,
                0,
                "12 states generated, 3 distinct states found",
            ),
            (
                "Iter17mRecBvImpliesBigCli",
                "---- MODULE Iter17mRecBvImpliesBigCli ----\nEXTENDS Integers, TLC\nCONSTANTS S, m1\nVARIABLES x, A\nSym == Permutations(S)\nInit == x \\in S /\\ A = {k \\in 1..5000000 : (k = 1 /\\ x = m1) \\/ k > 1}\nNext == \\E nx \\in S : x' = nx /\\ (LET x_alias == x  RECURSIVE P(_), Q(_), R(_), T(_)  P(n) == IF n <= 0 THEN 0 ELSE 1 + Q(n - 1)  Q(n) == IF n <= 0 THEN 0 ELSE 1 + P(n - 1)  R(n) == IF n <= 0 THEN x_alias ELSE T(n - 1)  T(n) == IF n <= 0 THEN x_alias ELSE R(n - 1) IN A' = {k \\in 1..5000000 : (k = 1) => (P(k + 29) = 30 /\\ (R(k + 19))' = m1)})\n====\n",
                sym_cfg,
                0,
                "9 states generated, 2 distinct states found",
            ),
            (
                "Iter17mLetPrimeOrExactCli",
                "---- MODULE Iter17mLetPrimeOrExactCli ----\nEXTENDS Integers\nVARIABLE x\nInit == x = 0\nNext == LET a == x IN (x' = 1 /\\ a' = 1) \\/ (x' = 2 /\\ a' = 2)\n====\n",
                plain_cfg,
                0,
                "7 states generated, 3 distinct states found",
            ),
            (
                "Iter17mLetPrimeExistsExactCli",
                "---- MODULE Iter17mLetPrimeExistsExactCli ----\nEXTENDS Integers\nVARIABLE x\nInit == x = 0\nNext == LET a == x IN \\E v \\in {1, 2} : x' = v /\\ a' = v\n====\n",
                plain_cfg,
                0,
                "7 states generated, 3 distinct states found",
            ),
        ];

        for &(name, src, cfg_src, exp_rc, expected_txt) in cases {
            let tla = spec_dir.join(format!("{name}.tla"));
            let cfg = spec_dir.join(format!("{name}.cfg"));
            fs::write(&tla, src).unwrap();
            fs::write(&cfg, cfg_src).unwrap();
            let cli_vec = vec![
                "-workers".to_owned(),
                "1".to_owned(),
                "-deadlock".to_owned(),
                "-config".to_owned(),
                cfg.to_string_lossy().into_owned(),
                tla.to_string_lossy().into_owned(),
            ];
            let hir_rc = super::run_check_mode(&hir_wrapper, &cli_vec);
            let aot_rc = super::run_check_mode(&aot_wrapper, &cli_vec);
            assert_eq!(hir_rc, exp_rc, "{name} HIR expected {exp_rc}");
            assert_eq!(aot_rc, exp_rc, "{name} AOT expected {exp_rc}");
            let bin = super::ensure_aot_binary(
                &spec_dir,
                name,
                &[],
                Some(&cache_dir),
                Some(&root),
                false,
            )
            .unwrap_or_else(|e| panic!("ensure_aot_binary({name}) failed: {}", e.into_message()));
            let out = Command::new(&bin)
                .args([
                    "-workers",
                    "1",
                    "-deadlock",
                    "-config",
                    &cfg.to_string_lossy(),
                    &tla.to_string_lossy(),
                ])
                .output()
                .unwrap();
            assert_eq!(out.status.code(), Some(exp_rc), "{name} bin exit");
            let stdout = String::from_utf8_lossy(&out.stdout);
            assert!(
                stdout.contains(expected_txt),
                "{name} expected `{expected_txt}` in AOT stdout, got:\n{stdout}"
            );
        }
    }

    #[cfg(not(eistla_bazel))]
    #[test]
    #[allow(clippy::too_many_lines)]
    fn f6_iter18_cli_and_aot_remediation_parity() {
        use std::{fs, process::Command};

        let manifest_dir = PathBuf::from(env!("CARGO_MANIFEST_DIR"));
        let root = manifest_dir
            .ancestors()
            .nth(2)
            .expect("workspace root")
            .to_path_buf();
        let tmp_guard = super::TempDirGuard::create("eistla_aot_f6_iter18").expect("temp dir");
        let tmp = tmp_guard.path();
        let spec_dir = tmp.join("specs");
        let cache_dir = tmp.join("cache");
        fs::create_dir_all(&spec_dir).unwrap();
        fs::create_dir_all(&cache_dir).unwrap();
        let hir_wrapper = super::WrapperFlags {
            aot: false,
            no_cache: false,
            cache_dir: None,
            eistla_root: None,
            modules: Vec::new(),
            extern_modules: Vec::new(),
        };
        let aot_wrapper = super::WrapperFlags {
            aot: true,
            no_cache: false,
            cache_dir: Some(cache_dir.clone()),
            eistla_root: Some(root.clone()),
            modules: Vec::new(),
            extern_modules: Vec::new(),
        };
        let sym_cfg = "CONSTANTS\n    S = {m1, m2, m3}\n    m1 = m1\nSYMMETRY Sym\nINIT Init\nNEXT Next\nCHECK_DEADLOCK FALSE\n";
        let prop_cfg = "SPECIFICATION Spec\nPROPERTY Prop\n";
        let inv_cfg = "INIT Init\nNEXT Next\nINVARIANT Inv\n";

        let cases: &[(&str, &str, &str, bool, i32, &str)] = &[
            (
                "Iter18FlippedRhsBoundsBigCli",
                "---- MODULE Iter18FlippedRhsBoundsBigCli ----\nEXTENDS Integers, TLC\nCONSTANTS S, m1\nVARIABLES x, A\nSym == Permutations(S)\nInit == x \\in S /\\ A = {k \\in 1..5000000 : (1 = k /\\ x = m1) \\/ 1 < k}\nNext == \\E nx \\in S : x' = nx /\\ A' = {k \\in 1..5000000 : IF 2 <= k /\\ 5000000 >= k THEN TRUE ELSE (x' = m1)}\n====\n",
                sym_cfg,
                true,
                0,
                "9 states generated, 2 distinct states found",
            ),
            (
                "Iter18NonBoundFlippedBigCli",
                "---- MODULE Iter18NonBoundFlippedBigCli ----\nEXTENDS Integers, TLC\nCONSTANTS S, m1\nVARIABLES x, A\nSym == Permutations(S)\nInit == x \\in S /\\ A = {k \\in 1..5000000 : (3 = k /\\ x = m1) \\/ (3 < k /\\ 4 <= k) \\/ (3 > k /\\ 2 >= k /\\ 2 /= k)}\nNext == \\E nx \\in S : x' = nx /\\ A' = {k \\in 1..5000000 : (k = 3 /\\ x' = m1) \\/ (k > 3 /\\ k >= 4) \\/ (k < 3 /\\ k <= 2 /\\ k /= 2)}\n====\n",
                sym_cfg,
                true,
                0,
                "9 states generated, 2 distinct states found",
            ),
            (
                "Iter18TempEEUnsoundTautologyCli",
                "---- MODULE Iter18TempEEUnsoundTautologyCli ----\nEXTENDS Naturals\nVARIABLE x\nInit == x = 0\nNext == x' = 1\nSpec == Init /\\ [][Next]_x /\\ WF_x(Next)\nProp == \\EE y : (y = 0 /\\ []<>(y = 1))\n====\n",
                prop_cfg,
                false,
                255,
                "Unbounded temporal quantifier",
            ),
            (
                "Iter18TempEEEventuallyCli",
                "---- MODULE Iter18TempEEEventuallyCli ----\nEXTENDS Naturals\nVARIABLE x\nInit == x = 0\nNext == x' = 1\nSpec == Init /\\ [][Next]_x /\\ WF_x(Next)\nProp == \\EE y : (y = 0 /\\ <>(y = 1))\n====\n",
                prop_cfg,
                false,
                255,
                "Unbounded temporal quantifier",
            ),
            (
                "Iter18TempEEUnsoundWitnessCli",
                "---- MODULE Iter18TempEEUnsoundWitnessCli ----\nEXTENDS Naturals\nVARIABLE x\nInit == x = 0\nNext == x' = 1\nSpec == Init /\\ [][Next]_x /\\ WF_x(Next)\nProp == \\EE y : (y = 0 /\\ []<>(x = y))\n====\n",
                prop_cfg,
                false,
                255,
                "Unbounded temporal quantifier",
            ),
            (
                "Iter18TempEEBoxedValidCli",
                "---- MODULE Iter18TempEEBoxedValidCli ----\nEXTENDS Naturals\nVARIABLE x\nInit == x = 0\nNext == x' = 1\nSpec == Init /\\ [][Next]_x /\\ WF_x(Next)\nProp == \\EE y : ([](y = x) /\\ <>(y = 1))\n====\n",
                prop_cfg,
                false,
                0,
                "3 states generated, 2 distinct states found",
            ),
            (
                "Iter18InvTypeErrOneTransCli",
                "---- MODULE Iter18InvTypeErrOneTransCli ----\nEXTENDS Integers\nVARIABLE x\nInit == x = 0\nNext == x' = 1\nInv == (x = 0) \\/ ({1} \\in {2, 3})\n====\n",
                inv_cfg,
                false,
                76,
                "2 states generated, 2 distinct states found",
            ),
            (
                "Iter18InvTypeErrTwoTransCli",
                "---- MODULE Iter18InvTypeErrTwoTransCli ----\nEXTENDS Integers\nVARIABLE x\nInit == x = 0\nNext == x' \\in {1, 2}\nInv == (x = 0) \\/ ({1} \\in {2, 3})\n====\n",
                inv_cfg,
                false,
                75,
                "2 states generated, 2 distinct states found",
            ),
        ];

        for &(name, src, cfg_src, no_deadlock, exp_rc, expected_txt) in cases {
            let tla = spec_dir.join(format!("{name}.tla"));
            let cfg = spec_dir.join(format!("{name}.cfg"));
            fs::write(&tla, src).unwrap();
            fs::write(&cfg, cfg_src).unwrap();
            let mut cli_vec = vec!["-workers".to_owned(), "1".to_owned()];
            if no_deadlock {
                cli_vec.push("-deadlock".to_owned());
            }
            cli_vec.extend([
                "-config".to_owned(),
                cfg.to_string_lossy().into_owned(),
                tla.to_string_lossy().into_owned(),
            ]);
            let hir_rc = super::run_check_mode(&hir_wrapper, &cli_vec);
            let aot_rc = super::run_check_mode(&aot_wrapper, &cli_vec);
            assert_eq!(hir_rc, exp_rc, "{name} HIR expected {exp_rc}");
            assert_eq!(aot_rc, exp_rc, "{name} AOT expected {exp_rc}");
            let bin = super::ensure_aot_binary(
                &spec_dir,
                name,
                &[],
                Some(&cache_dir),
                Some(&root),
                false,
            )
            .unwrap_or_else(|e| panic!("ensure_aot_binary({name}) failed: {}", e.into_message()));
            let mut args = vec!["-workers".to_owned(), "1".to_owned()];
            if no_deadlock {
                args.push("-deadlock".to_owned());
            }
            args.extend([
                "-config".to_owned(),
                cfg.to_string_lossy().into_owned(),
                tla.to_string_lossy().into_owned(),
            ]);
            let out = Command::new(&bin).args(&args).output().unwrap();
            assert_eq!(out.status.code(), Some(exp_rc), "{name} bin exit");
            let combined = format!(
                "{}\n{}",
                String::from_utf8_lossy(&out.stdout),
                String::from_utf8_lossy(&out.stderr)
            );
            assert!(
                combined.contains(expected_txt),
                "{name} expected `{expected_txt}` in AOT output, got:\n{combined}"
            );
        }
    }

    #[cfg(not(eistla_bazel))]
    #[test]
    #[allow(clippy::too_many_lines)]
    fn f6_iter18b_cli_and_aot_continue_and_mixed_eval_parity() {
        use std::{fs, process::Command};

        type CliCase18b<'a> = (&'a str, &'a str, &'a str, bool, i32, &'a [&'a str]);

        let manifest_dir = PathBuf::from(env!("CARGO_MANIFEST_DIR"));
        let root = manifest_dir
            .ancestors()
            .nth(2)
            .expect("workspace root")
            .to_path_buf();
        let tmp_guard = super::TempDirGuard::create("eistla_aot_f6_iter18b").expect("temp dir");
        let tmp = tmp_guard.path();
        let spec_dir = tmp.join("specs");
        let cache_dir = tmp.join("cache");
        fs::create_dir_all(&spec_dir).unwrap();
        fs::create_dir_all(&cache_dir).unwrap();
        let hir_wrapper = super::WrapperFlags {
            aot: false,
            no_cache: false,
            cache_dir: None,
            eistla_root: None,
            modules: Vec::new(),
            extern_modules: Vec::new(),
        };
        let aot_wrapper = super::WrapperFlags {
            aot: true,
            no_cache: false,
            cache_dir: Some(cache_dir.clone()),
            eistla_root: Some(root.clone()),
            modules: Vec::new(),
            extern_modules: Vec::new(),
        };
        let inv_cfg = "INIT Init\nNEXT Next\nINVARIANT Inv\n";
        let inv_ap_cfg = "INIT Init\nNEXT Next\nINVARIANT Inv\nPROPERTY AP\n";

        let cases: &[CliCase18b<'_>] = &[
            (
                "Iter18bContRemoteCli",
                "---- MODULE Iter18bContRemoteCli ----\nEXTENDS Integers\nVARIABLE x\nInit == x = 0\nNext == (x < 5 /\\ x' = x + 1) \\/ (x = 5 /\\ x' = 5)\nInv == x < 3\nAP == [][x' >= x]_x\n====\n",
                inv_ap_cfg,
                true,
                0,
                &[
                    "Error: Invariant Inv is violated.",
                    "Model checking completed. No error has been found.",
                    "7 states generated, 6 distinct states found",
                ],
            ),
            (
                "Iter18bContinueTwoInvTypeErrCli",
                "---- MODULE Iter18bContinueTwoInvTypeErrCli ----\nEXTENDS Integers\nVARIABLE x\nInit == x = 0\nNext == x' \\in {1, 2}\nInv == (x = 0) \\/ ({1} \\in {2, 3})\n====\n",
                inv_cfg,
                true,
                75,
                &["Attempted to ", "3 distinct states found"],
            ),
            (
                "Iter18bContinueInvTypeErrAndFalseCli",
                "---- MODULE Iter18bContinueInvTypeErrAndFalseCli ----\nEXTENDS Integers\nVARIABLE x\nInit == x = 0\nNext == x' \\in {1, 2}\nInv == IF x = 0 THEN TRUE ELSE IF x = 1 THEN ({1} \\in {2, 3}) ELSE FALSE\n====\n",
                inv_cfg,
                true,
                255,
                &[
                    "Attempted to ",
                    "Error: Invariant Inv is violated.",
                    "3 distinct states found",
                ],
            ),
            (
                "Iter18bInvTypeErrPlusNextDivZeroCli",
                "---- MODULE Iter18bInvTypeErrPlusNextDivZeroCli ----\nEXTENDS Integers\nVARIABLE x\nInit == x = 0\nNext == (x' = 1) \\/ (x' = (1 \\div 0))\nInv == (x = 0) \\/ ({1} \\in {2, 3})\n====\n",
                inv_cfg,
                false,
                255,
                &[
                    "Attempted to ",
                    "2 states generated, 2 distinct states found",
                ],
            ),
        ];

        for &(name, src, cfg_src, cont, exp_rc, req_subs) in cases {
            let tla = spec_dir.join(format!("{name}.tla"));
            let cfg = spec_dir.join(format!("{name}.cfg"));
            fs::write(&tla, src).unwrap();
            fs::write(&cfg, cfg_src).unwrap();
            let mut cli_vec = vec!["-workers".to_owned(), "1".to_owned()];
            if cont {
                cli_vec.push("-continue".to_owned());
            }
            cli_vec.extend([
                "-config".to_owned(),
                cfg.to_string_lossy().into_owned(),
                tla.to_string_lossy().into_owned(),
            ]);
            let hir_rc = super::run_check_mode(&hir_wrapper, &cli_vec);
            let aot_rc = super::run_check_mode(&aot_wrapper, &cli_vec);
            assert_eq!(hir_rc, exp_rc, "{name} HIR expected {exp_rc}");
            assert_eq!(aot_rc, exp_rc, "{name} AOT expected {exp_rc}");
            let bin = super::ensure_aot_binary(
                &spec_dir,
                name,
                &[],
                Some(&cache_dir),
                Some(&root),
                false,
            )
            .unwrap_or_else(|e| panic!("ensure_aot_binary({name}) failed: {}", e.into_message()));
            let out = Command::new(&bin).args(&cli_vec).output().unwrap();
            assert_eq!(out.status.code(), Some(exp_rc), "{name} bin exit");
            let combined = format!(
                "{}\n{}",
                String::from_utf8_lossy(&out.stdout),
                String::from_utf8_lossy(&out.stderr)
            );
            for sub in req_subs {
                assert!(
                    combined.contains(sub),
                    "{name} expected `{sub}` in AOT output, got:\n{combined}"
                );
            }
        }
    }

    #[cfg(not(eistla_bazel))]
    #[test]
    #[allow(clippy::too_many_lines)]
    fn f6_iter19_bugs_1_to_5_cli_aot_parity() {
        use std::{fs, process::Command};

        let manifest_dir = PathBuf::from(env!("CARGO_MANIFEST_DIR"));
        let root = manifest_dir
            .ancestors()
            .nth(2)
            .expect("workspace root")
            .to_path_buf();
        let tmp_guard = super::TempDirGuard::create("eistla_aot_f6_iter19").expect("temp dir");
        let tmp = tmp_guard.path();
        let spec_dir = tmp.join("specs");
        let cache_dir = tmp.join("aot_cache");
        fs::create_dir_all(&spec_dir).unwrap();
        fs::create_dir_all(&cache_dir).unwrap();

        let hir_wrapper = super::WrapperFlags {
            aot: false,
            no_cache: false,
            cache_dir: None,
            eistla_root: None,
            modules: Vec::new(),
            extern_modules: Vec::new(),
        };
        let inv_cfg = "INIT Init\nNEXT Next\nINVARIANT Inv\n";
        let multi_inv_cfg = "INIT Init\nNEXT Next\nINVARIANT Inv1\nINVARIANT Inv2\n";

        let compile_and_run =
            |name: &str, src: &str, cfg_src: &str, args: &[String]| -> (i32, String) {
                let tla = spec_dir.join(format!("{name}.tla"));
                let cfg = spec_dir.join(format!("{name}.cfg"));
                fs::write(&tla, src).unwrap();
                fs::write(&cfg, cfg_src).unwrap();
                let mut full_args = args.to_vec();
                full_args.extend([
                    "-config".to_owned(),
                    cfg.to_string_lossy().into_owned(),
                    tla.to_string_lossy().into_owned(),
                ]);
                let hir_rc = super::run_check_mode(&hir_wrapper, &full_args);
                let bin = super::ensure_aot_binary(
                    &spec_dir,
                    name,
                    &[],
                    Some(&cache_dir),
                    Some(&root),
                    false,
                )
                .unwrap_or_else(|e| {
                    panic!("ensure_aot_binary({name}) failed: {}", e.into_message())
                });
                let out = Command::new(&bin)
                    .current_dir(&spec_dir)
                    .args(&full_args)
                    .output()
                    .unwrap();
                let aot_rc = out.status.code().unwrap_or(-1);
                assert_eq!(hir_rc, aot_rc, "{name} HIR ({hir_rc}) != AOT ({aot_rc})");
                let txt = format!(
                    "{}\n{}",
                    String::from_utf8_lossy(&out.stdout),
                    String::from_utf8_lossy(&out.stderr)
                );
                (aot_rc, txt)
            };

        // Bug 1: non-Init -continue short-circuit vs Init -continue
        let (rc_b1, txt_b1) = compile_and_run(
            "Iter19AotB1NonInit",
            "---- MODULE Iter19AotB1NonInit ----\nEXTENDS Integers\nVARIABLE x\nInit == x = 0\nNext == (x = 0 /\\ x' = 1) \\/ (x = 1 /\\ x' = 1)\nInv1 == x = 0\nInv2 == x = 0 \\/ (1 \\div 0 = 0)\n====\n",
            multi_inv_cfg,
            &[
                "-workers".to_owned(),
                "1".to_owned(),
                "-continue".to_owned(),
            ],
        );
        assert_eq!(rc_b1, 0, "Bug1 non-Init AOT:\n{txt_b1}");
        assert!(!txt_b1.contains("division by zero"), "Bug1 AOT:\n{txt_b1}");

        let (rc_b1_init, txt_b1_init) = compile_and_run(
            "Iter19AotB1Init",
            "---- MODULE Iter19AotB1Init ----\nEXTENDS Integers\nVARIABLE x\nInit == x = 0\nNext == x' = x\nInv1 == x = 1\nInv2 == 1 \\div 0 = 0\n====\n",
            multi_inv_cfg,
            &[
                "-workers".to_owned(),
                "1".to_owned(),
                "-continue".to_owned(),
            ],
        );
        assert_eq!(rc_b1_init, 75, "Bug1 Init AOT:\n{txt_b1_init}");

        // Bug 2: -dfid -continue state machine
        let (rc_b2, txt_b2) = compile_and_run(
            "Iter19AotB2Dfid",
            "---- MODULE Iter19AotB2Dfid ----\nEXTENDS Integers\nVARIABLE x\nInit == x = 0\nNext == (x = 0 /\\ x' \\in 1..3) \\/ (x /= 0 /\\ x' = x + 10)\nInv == x = 0 \\/ x = 1 \\/ (x = 2 /\\ ({1} \\in {2, 3}))\n====\n",
            inv_cfg,
            &[
                "-workers".to_owned(),
                "1".to_owned(),
                "-dfid".to_owned(),
                "4".to_owned(),
                "-continue".to_owned(),
            ],
        );
        assert_eq!(rc_b2, 255, "Bug2 DFID AOT:\n{txt_b2}");
        assert!(
            !txt_b2.contains("Error: Invariant Inv is violated."),
            "Bug2 DFID AOT:\n{txt_b2}"
        );

        // Bug 3: M_fail empty frontier must not write vars.chkpt
        let meta_mfail = tmp.join("meta_mfail");
        let (rc_b3, txt_b3) = compile_and_run(
            "Iter19AotB3MFail",
            "---- MODULE Iter19AotB3MFail ----\nEXTENDS Integers\nVARIABLE x\nInit == x = 0\nNext == x = 0 /\\ x' = 1\nInv == x = 0\n====\n",
            inv_cfg,
            &[
                "-workers".to_owned(),
                "1".to_owned(),
                "-checkpoint".to_owned(),
                "0".to_owned(),
                "-metadir".to_owned(),
                meta_mfail.to_string_lossy().into_owned(),
            ],
        );
        assert_eq!(rc_b3, 12, "Bug3 M_fail AOT:\n{txt_b3}");
        let has_chk = fs::read_dir(&meta_mfail)
            .is_ok_and(|mut it| it.any(|e| e.is_ok_and(|d| d.path().join("vars.chkpt").is_file())));
        assert!(!has_chk, "Bug3 M_fail must not create vars.chkpt");

        // Bug 4: -generateSpecTE for SetPred + LazyFunc + RecFunc + SYMMETRY + captured atom
        let te_work = tmp.join("specte_work");
        fs::create_dir_all(&te_work).unwrap();
        let te_tla_src = "---- MODULE Iter19AotB4SpecTE ----\nEXTENDS Integers, TLC\nCONSTANT S\nVARIABLES x, s, f, r\nSym == Permutations(S)\nRec[n \\in {0, 1}] == IF n = 0 THEN 1 ELSE Rec[n - 1]\nInit == x \\in S /\\ s = {k \\in 1..200 : k > 0} /\\ f = [k \\in 1..200 |-> IF k = 1 THEN x ELSE k] /\\ r = Rec\nNext == x' = x /\\ s' = s /\\ f' = f /\\ r' = r\nInv == FALSE /\\ x = x\n====\n";
        let te_cfg_src =
            "CONSTANTS\n    S = {a1, a2}\nSYMMETRY Sym\nINIT Init\nNEXT Next\nINVARIANT Inv\n";
        let te_in_tla = te_work.join("Iter19AotB4SpecTE.tla");
        let te_in_cfg = te_work.join("Iter19AotB4SpecTE.cfg");
        fs::write(&te_in_tla, te_tla_src).unwrap();
        fs::write(&te_in_cfg, te_cfg_src).unwrap();
        let bin_b4 = super::ensure_aot_binary(
            &te_work,
            "Iter19AotB4SpecTE",
            &[],
            Some(&cache_dir),
            Some(&root),
            false,
        )
        .unwrap_or_else(|e| panic!("ensure_aot_binary(B4) failed: {}", e.into_message()));
        let out_b4 = Command::new(&bin_b4)
            .current_dir(&te_work)
            .args([
                "-workers",
                "1",
                "-generateSpecTE",
                "-config",
                &te_in_cfg.to_string_lossy(),
                &te_in_tla.to_string_lossy(),
            ])
            .output()
            .unwrap();
        assert_eq!(out_b4.status.code(), Some(12));
        let gen_tla = fs::read_to_string(te_work.join("SpecTE.tla")).unwrap();
        let gen_cfg = fs::read_to_string(te_work.join("SpecTE.cfg")).unwrap();
        assert!(!gen_tla.contains("<set filter>"), "SpecTE.tla:\n{gen_tla}");
        assert!(
            !gen_tla.contains("[<lazy function"),
            "SpecTE.tla:\n{gen_tla}"
        );
        assert!(gen_tla.contains("CONSTANT"), "SpecTE.tla:\n{gen_tla}");
        assert!(gen_cfg.contains("SYMMETRY Sym"), "SpecTE.cfg:\n{gen_cfg}");
        let recheck_rc = super::run_check_mode(
            &hir_wrapper,
            &[
                "-workers".to_owned(),
                "1".to_owned(),
                "-deadlock".to_owned(),
                "-config".to_owned(),
                te_work.join("SpecTE.cfg").to_string_lossy().into_owned(),
                te_work.join("SpecTE.tla").to_string_lossy().into_owned(),
            ],
        );
        assert!(
            recheck_rc == 0 || recheck_rc == 12,
            "generated SpecTE.tla/SpecTE.cfg must parse & run cleanly (got rc={recheck_rc})"
        );
        // Also verify 1..5000000 + Nat -generateSpecTE emits valid ASTs without enumerating.
        let te_big_work = tmp.join("specte_big");
        fs::create_dir_all(&te_big_work).unwrap();
        let big_tla = te_big_work.join("Iter19B4Big.tla");
        let big_cfg = te_big_work.join("Iter19B4Big.cfg");
        fs::write(
            &big_tla,
            "---- MODULE Iter19B4Big ----\nEXTENDS Naturals\nVARIABLES s, f\nInit == s = {k \\in Nat : k > 0} /\\ f = [k \\in 1..5000000 |-> k]\nNext == s' = s /\\ f' = f\nInv == FALSE /\\ s = s\n====\n",
        )
        .unwrap();
        fs::write(&big_cfg, inv_cfg).unwrap();
        let big_rc = super::run_check_mode(
            &hir_wrapper,
            &[
                "-workers".to_owned(),
                "1".to_owned(),
                "-generateSpecTE".to_owned(),
                "-config".to_owned(),
                big_cfg.to_string_lossy().into_owned(),
                big_tla.to_string_lossy().into_owned(),
            ],
        );
        assert_eq!(big_rc, 12);
        let big_te = fs::read_to_string(te_big_work.join("SpecTE.tla")).unwrap();
        assert!(!big_te.contains("<set filter>"), "SpecTE.tla:\n{big_te}");
        assert!(!big_te.contains("[<lazy function"), "SpecTE.tla:\n{big_te}");
        assert!(
            big_te.contains("Nat") && big_te.contains("1..5000000"),
            "SpecTE.tla:\n{big_te}"
        );

        // Bug 5: -dump dot records violating child node + edge in AOT
        let dot_path = tmp.join("aot_b5.dot");
        let (rc_b5, txt_b5) = compile_and_run(
            "Iter19AotB5Dump",
            "---- MODULE Iter19AotB5Dump ----\nEXTENDS Integers\nVARIABLE x\nInit == x = 0\nNext == x = 0 /\\ x' = 1\nInv == x = 0\n====\n",
            inv_cfg,
            &[
                "-workers".to_owned(),
                "1".to_owned(),
                "-dump".to_owned(),
                "dot".to_owned(),
                dot_path.to_string_lossy().into_owned(),
            ],
        );
        assert_eq!(rc_b5, 12, "Bug5 AOT:\n{txt_b5}");
        let dot_txt = fs::read_to_string(&dot_path).unwrap();
        assert!(
            dot_txt.contains("x = 1") && dot_txt.contains("->"),
            "Bug5 AOT .dot:\n{dot_txt}"
        );
    }

    #[cfg(not(eistla_bazel))]
    #[test]
    #[allow(clippy::too_many_lines)]
    fn f6_iter19b_specte_multistate_and_dfid_act_prop_parity() {
        use std::{fs, process::Command};

        let manifest_dir = PathBuf::from(env!("CARGO_MANIFEST_DIR"));
        let root = manifest_dir
            .ancestors()
            .nth(2)
            .expect("workspace root")
            .to_path_buf();
        let tmp_guard = super::TempDirGuard::create("eistla_aot_f6_iter19b").expect("temp dir");
        let tmp = tmp_guard.path();
        let cache_dir = tmp.join("aot_cache");
        fs::create_dir_all(&cache_dir).unwrap();

        let hir_wrapper = super::WrapperFlags {
            aot: false,
            no_cache: false,
            cache_dir: None,
            eistla_root: None,
            modules: Vec::new(),
            extern_modules: Vec::new(),
        };

        let verify_specte_multistate = |name: &str, tla_src: &str, cfg_src: &str| {
            let work = tmp.join(name);
            fs::create_dir_all(&work).unwrap();
            let tla_p = work.join(format!("{name}.tla"));
            let cfg_p = work.join(format!("{name}.cfg"));
            fs::write(&tla_p, tla_src).unwrap();
            fs::write(&cfg_p, cfg_src).unwrap();
            let gen_rc = super::run_check_mode(
                &hir_wrapper,
                &[
                    "-workers".to_owned(),
                    "1".to_owned(),
                    "-deadlock".to_owned(),
                    "-generateSpecTE".to_owned(),
                    "-config".to_owned(),
                    cfg_p.to_string_lossy().into_owned(),
                    tla_p.to_string_lossy().into_owned(),
                ],
            );
            assert_eq!(gen_rc, 12, "{name} -generateSpecTE expected rc=12");

            let te_tla = work.join("SpecTE.tla");
            let te_cfg = work.join("SpecTE.cfg");
            let te_txt = fs::read_to_string(&te_tla).unwrap();
            assert!(!te_txt.contains("<set filter>"), "{name}:\n{te_txt}");
            assert!(!te_txt.contains("[<lazy function"), "{name}:\n{te_txt}");
            assert!(!te_txt.contains(" @@ "), "{name} used @@:\n{te_txt}");

            let recheck_hir = super::run_check_mode(
                &hir_wrapper,
                &[
                    "-workers".to_owned(),
                    "1".to_owned(),
                    "-deadlock".to_owned(),
                    "-config".to_owned(),
                    te_cfg.to_string_lossy().into_owned(),
                    te_tla.to_string_lossy().into_owned(),
                ],
            );
            assert_eq!(
                recheck_hir, 12,
                "{name} HIR SpecTE recheck expected 12, got {recheck_hir}\n{te_txt}"
            );

            let bin = super::ensure_aot_binary(
                &work,
                "SpecTE",
                &[],
                Some(&cache_dir),
                Some(&root),
                false,
            )
            .unwrap_or_else(|e| {
                panic!(
                    "ensure_aot_binary({name} SpecTE) failed: {}",
                    e.into_message()
                )
            });
            let out_aot = Command::new(&bin)
                .current_dir(&work)
                .args([
                    "-workers",
                    "1",
                    "-deadlock",
                    "-config",
                    &te_cfg.to_string_lossy(),
                    &te_tla.to_string_lossy(),
                ])
                .output()
                .unwrap();
            assert_eq!(
                out_aot.status.code(),
                Some(12),
                "{name} AOT SpecTE recheck failed:\n{}\n{}",
                String::from_utf8_lossy(&out_aot.stdout),
                String::from_utf8_lossy(&out_aot.stderr)
            );
        };

        verify_specte_multistate(
            "Iter19bBug4RepA",
            "---- MODULE Iter19bBug4RepA ----\nEXTENDS Integers\nVARIABLES x, s, f\nInit == x = 0 /\\ s = {k \\in 1..5000000 : k % 2 = 0} /\\ f = [k \\in 1..5000000 |-> k + 1]\nNext == x < 2 /\\ x' = x + 1 /\\ UNCHANGED <<s, f>>\nInv == x < 2\n====\n",
            "INIT Init\nNEXT Next\nINVARIANT Inv\n",
        );
        verify_specte_multistate(
            "Iter19bNatMulti",
            "---- MODULE Iter19bNatMulti ----\nEXTENDS Integers\nVARIABLES s, x\nView == x\nInit == x = 0 /\\ s = {k \\in Nat : k > 0}\nNext == x < 2 /\\ x' = x + 1 /\\ s' = {k \\in Nat : k > x'}\nInv == x < 2\n====\n",
            "INIT Init\nNEXT Next\nVIEW View\nINVARIANT Inv\n",
        );
        verify_specte_multistate(
            "Iter19bExceptRec",
            "---- MODULE Iter19bExceptRec ----\nEXTENDS Integers\nVARIABLES x, f, g\nRec[n \\in 1..5000000] == IF n = 1 THEN 1 ELSE Rec[n - 1] + 1\nInit == x = 0 /\\ f = [Rec EXCEPT ![2] = 99] /\\ g = [k \\in 1..5000000 |-> IF k = 1 THEN x ELSE 7]\nNext == x < 2 /\\ x' = x + 1 /\\ f' = f /\\ g' = [g EXCEPT ![2] = 42]\nInv == x < 2\n====\n",
            "INIT Init\nNEXT Next\nINVARIANT Inv\n",
        );
        verify_specte_multistate(
            "P61d_TupleSetPredFirst",
            "---- MODULE P61d_TupleSetPredFirst ----\nEXTENDS Integers\nVARIABLE t\nInit == t = <<{k \\in 1..5000000 : k > 0}, 0>>\nNext == t[2] < 2 /\\ t' = <<{k \\in 1..5000000 : k > t[2] + 1}, t[2] + 1>>\nInv == t[2] < 2\n====\n",
            "INIT Init\nNEXT Next\nINVARIANT Inv\n",
        );
        verify_specte_multistate(
            "P61d_RecordSetPredFirst",
            "---- MODULE P61d_RecordSetPredFirst ----\nEXTENDS Integers\nVARIABLE r\nInit == r = [a |-> {k \\in 1..5000000 : k > 0}, z |-> 0]\nNext == r.z < 2 /\\ r' = [a |-> {k \\in 1..5000000 : k > r.z + 1}, z |-> r.z + 1]\nInv == r.z < 2\n====\n",
            "INIT Init\nNEXT Next\nINVARIANT Inv\n",
        );

        // Finding 4: D3_ActPropAndInvErr AOT parity
        let d3_work = tmp.join("Iter19bD3");
        fs::create_dir_all(&d3_work).unwrap();
        let d3_tla = d3_work.join("Iter19bD3.tla");
        let d3_cfg = d3_work.join("Iter19bD3.cfg");
        fs::write(
            &d3_tla,
            "---- MODULE Iter19bD3 ----\nEXTENDS Integers\nVARIABLE x\nInit == x = 0\nNext == x = 0 /\\ x' \\in 1..3\nInv == x /= 1 \\/ ({1} \\in {2, 3})\nProp == [][x' /= 2]_x\n====\n",
        )
        .unwrap();
        fs::write(
            &d3_cfg,
            "INIT Init\nNEXT Next\nINVARIANT Inv\nPROPERTY Prop\n",
        )
        .unwrap();
        let d3_bin = super::ensure_aot_binary(
            &d3_work,
            "Iter19bD3",
            &[],
            Some(&cache_dir),
            Some(&root),
            false,
        )
        .unwrap_or_else(|e| panic!("ensure_aot_binary(D3) failed: {}", e.into_message()));
        let d3_out = Command::new(&d3_bin)
            .current_dir(&d3_work)
            .args([
                "-deadlock",
                "-workers",
                "1",
                "-dfid",
                "4",
                "-continue",
                "-config",
                &d3_cfg.to_string_lossy(),
                &d3_tla.to_string_lossy(),
            ])
            .output()
            .unwrap();
        assert_eq!(d3_out.status.code(), Some(255));

        // Iter19c: D3ActConstraint & D3ActActionConstraint AOT parity
        for (name, c_line) in [
            ("D3ActConstraint", "CONSTRAINT C\n"),
            ("D3ActActionConstraint", "ACTION_CONSTRAINT AC\n"),
        ] {
            let cw = tmp.join(name);
            fs::create_dir_all(&cw).unwrap();
            let ctla = cw.join(format!("{name}.tla"));
            let ccfg = cw.join(format!("{name}.cfg"));
            fs::write(
                &ctla,
                format!(
                    "---- MODULE {name} ----\nEXTENDS Integers\nVARIABLE x\nInit == x = 0\nNext == x = 0 /\\ x' \\in 1..3\nInv == x /= 1 \\/ ({{1}} \\in {{2, 3}})\nC == x /= 2\nAC == x' /= 2\nProp == [][x' /= 2]_x\n====\n"
                ),
            )
            .unwrap();
            fs::write(
                &ccfg,
                format!("INIT Init\nNEXT Next\nINVARIANT Inv\n{c_line}PROPERTY Prop\n"),
            )
            .unwrap();
            let cbin =
                super::ensure_aot_binary(&cw, name, &[], Some(&cache_dir), Some(&root), false)
                    .unwrap_or_else(|e| {
                        panic!("ensure_aot_binary({name}) failed: {}", e.into_message())
                    });
            let out_cont = Command::new(&cbin)
                .current_dir(&cw)
                .args([
                    "-deadlock",
                    "-workers",
                    "1",
                    "-dfid",
                    "4",
                    "-continue",
                    "-config",
                    &ccfg.to_string_lossy(),
                    &ctla.to_string_lossy(),
                ])
                .output()
                .unwrap();
            assert_eq!(out_cont.status.code(), Some(255), "{name} -continue");
            let out_nocont = Command::new(&cbin)
                .current_dir(&cw)
                .args([
                    "-deadlock",
                    "-workers",
                    "1",
                    "-dfid",
                    "4",
                    "-config",
                    &ccfg.to_string_lossy(),
                    &ctla.to_string_lossy(),
                ])
                .output()
                .unwrap();
            assert_eq!(out_nocont.status.code(), Some(13), "{name} no-continue");
        }

        // Iter19d: compatible_shapes_for_defer preserves TypeError / InfiniteSet (rc=75) in HIR & AOT
        for (name, tla_src, cfg_src) in [
            (
                "T5_SetOfSetPredVsInt",
                "---- MODULE T5_SetOfSetPredVsInt ----\nEXTENDS Integers\nVARIABLE y\nInit == y = 0\nNext == y' = y\nInv == ~((<<{{k \\in 1..5000000 : k > 0}}, 1>> = <<{1}, 2>>))\n====\n",
                "INIT Init\nNEXT Next\nINVARIANT Inv\n",
            ),
            (
                "T7_SetPredVsEmptySet",
                "---- MODULE T7_SetPredVsEmptySet ----\nEXTENDS Integers\nVARIABLE y\nInit == y = 0\nNext == y' = y\nInv == ~((<<{k \\in 1..5000000 : k > 0}, 1>> = <<{}, 2>>))\n====\n",
                "INIT Init\nNEXT Next\nINVARIANT Inv\n",
            ),
            (
                "A6_StateVar_Negated",
                "---- MODULE A6_StateVar_Negated ----\nEXTENDS Integers\nVARIABLE y\nInit == y = <<[k \\in 1..5000000 |-> \"abc\"], 1>>\nNext == y' = y\nInv == ~(y = <<[k \\in 1..5000000 |-> 1], 2>>)\n====\n",
                "INIT Init\nNEXT Next\nINVARIANT Inv\n",
            ),
            (
                "A4Func01",
                "---- MODULE A4Func01 ----\nEXTENDS Integers\nVARIABLE y\nInit == y = <<[k \\in {0, 1} |-> {j \\in 1..5000000 : j > 0}], 1>>\nNext == y' = y\nInv == ~(y = <<[k \\in {0, 1} |-> \"abc\"], 2>>)\n====\n",
                "INIT Init\nNEXT Next\nINVARIANT Inv\n",
            ),
        ] {
            let pw = tmp.join(name);
            fs::create_dir_all(&pw).unwrap();
            let ptla = pw.join(format!("{name}.tla"));
            let pcfg = pw.join(format!("{name}.cfg"));
            fs::write(&ptla, tla_src).unwrap();
            fs::write(&pcfg, cfg_src).unwrap();
            let hir_rc = super::run_check_mode(
                &hir_wrapper,
                &[
                    "-deadlock".to_owned(),
                    "-workers".to_owned(),
                    "1".to_owned(),
                    "-config".to_owned(),
                    pcfg.to_string_lossy().into_owned(),
                    ptla.to_string_lossy().into_owned(),
                ],
            );
            assert_eq!(hir_rc, 75, "{name} HIR expected rc=75");
            let pbin =
                super::ensure_aot_binary(&pw, name, &[], Some(&cache_dir), Some(&root), false)
                    .unwrap_or_else(|e| {
                        panic!("ensure_aot_binary({name}) failed: {}", e.into_message())
                    });
            let aot_out = Command::new(&pbin)
                .current_dir(&pw)
                .args([
                    "-deadlock",
                    "-workers",
                    "1",
                    "-config",
                    &pcfg.to_string_lossy(),
                    &ptla.to_string_lossy(),
                ])
                .output()
                .unwrap();
            assert_eq!(
                aot_out.status.code(),
                Some(75),
                "{name} AOT expected rc=75:\n{}\n{}",
                String::from_utf8_lossy(&aot_out.stdout),
                String::from_utf8_lossy(&aot_out.stderr)
            );
        }

        // Iter19e: SetPred vs Atom and Func/AtomFunc pair-by-pair (key, val) + SetPred codomain parity
        for (name, expected_rc, tla_src, cfg_src) in [
            (
                "D1_SetPredEqAtom_Direct",
                75,
                "---- MODULE D1_SetPredEqAtom_Direct ----\nEXTENDS Integers\nCONSTANT m1\nVARIABLE y\nInit == y = 0\nNext == y' = y\nInv == ~({k \\in 1..5000000 : k > 0} = m1)\n====\n",
                "CONSTANT m1 = m1\nINIT Init\nNEXT Next\nINVARIANT Inv\n",
            ),
            (
                "D2_AtomEqSetPred_Direct",
                75,
                "---- MODULE D2_AtomEqSetPred_Direct ----\nEXTENDS Integers\nCONSTANT m1\nVARIABLE y\nInit == y = 0\nNext == y' = y\nInv == ~(m1 = {k \\in 1..5000000 : k > 0})\n====\n",
                "CONSTANT m1 = m1\nINIT Init\nNEXT Next\nINVARIANT Inv\n",
            ),
            (
                "D3_TupleAtomFirstVsSetPred",
                75,
                "---- MODULE D3_TupleAtomFirstVsSetPred ----\nEXTENDS Integers\nCONSTANT m1\nVARIABLE y\nInit == y = 0\nNext == y' = y\nInv == ~(<<m1, 1>> = <<{k \\in 1..5000000 : k > 0}, 2>>)\n====\n",
                "CONSTANT m1 = m1\nINIT Init\nNEXT Next\nINVARIANT Inv\n",
            ),
            (
                "N7_SetPredVsModelVal",
                75,
                "---- MODULE N7_SetPredVsModelVal ----\nEXTENDS Integers\nCONSTANT m1\nVARIABLE y\nInit == y = 0\nNext == y' = y\nInv == ~(<<{k \\in 1..5000000 : k > 0}, 1>> = <<m1, 2>>)\n====\n",
                "CONSTANT m1 = m1\nINIT Init\nNEXT Next\nINVARIANT Inv\n",
            ),
            (
                "N7b_SetPredVsModelVal_Positive",
                75,
                "---- MODULE N7b_SetPredVsModelVal_Positive ----\nEXTENDS Integers\nCONSTANT m1\nVARIABLE y\nInit == y = 0\nNext == y' = y\nInv == <<{k \\in 1..5000000 : k > 0}, 1>> = <<m1, 2>>\n====\n",
                "CONSTANT m1 = m1\nINIT Init\nNEXT Next\nINVARIANT Inv\n",
            ),
            (
                "N7c_LazyFuncVsModelVal",
                0,
                "---- MODULE N7c_LazyFuncVsModelVal ----\nEXTENDS Integers\nCONSTANT m1\nVARIABLE y\nInit == y = 0\nNext == y' = y\nInv == ~([k \\in 1..5000000 |-> k] = m1)\n====\n",
                "CONSTANT m1 = m1\nINIT Init\nNEXT Next\nINVARIANT Inv\n",
            ),
            (
                "D4_AtomFuncDomMismatch_Direct",
                75,
                "---- MODULE D4_AtomFuncDomMismatch_Direct ----\nEXTENDS Integers\nCONSTANT m1, m2, m3\nVARIABLE y\nInit == y = 0\nNext == y' = y\nInv == ~([k \\in {m1, m2} |-> \"a\"] = [k \\in {m1, m3} |-> 1])\n====\n",
                "CONSTANT m1 = m1\nCONSTANT m2 = m2\nCONSTANT m3 = m3\nINIT Init\nNEXT Next\nINVARIANT Inv\n",
            ),
            (
                "D5_AtomFuncDomMismatch_SameValType",
                0,
                "---- MODULE D5_AtomFuncDomMismatch_SameValType ----\nEXTENDS Integers\nCONSTANT m1, m2, m3\nVARIABLE y\nInit == y = 0\nNext == y' = y\nInv == ~([k \\in {m1, m2} |-> \"a\"] = [k \\in {m1, m3} |-> \"b\"])\n====\n",
                "CONSTANT m1 = m1\nCONSTANT m2 = m2\nCONSTANT m3 = m3\nINIT Init\nNEXT Next\nINVARIANT Inv\n",
            ),
            (
                "D6_IntFuncDomMismatch_DiffValType",
                75,
                "---- MODULE D6_IntFuncDomMismatch_DiffValType ----\nEXTENDS Integers\nVARIABLE y\nInit == y = 0\nNext == y' = y\nInv == ~([k \\in {1, 2} |-> \"a\"] = [k \\in {1, 3} |-> 1])\n====\n",
                "INIT Init\nNEXT Next\nINVARIANT Inv\n",
            ),
            (
                "D7_IntFuncDisjointDom_DiffValType",
                0,
                "---- MODULE D7_IntFuncDisjointDom_DiffValType ----\nEXTENDS Integers\nVARIABLE y\nInit == y = 0\nNext == y' = y\nInv == ~([k \\in {1} |-> \"a\"] = [k \\in {2} |-> 1])\n====\n",
                "INIT Init\nNEXT Next\nINVARIANT Inv\n",
            ),
            (
                "F1_AtomVsInt_StrVsInt",
                0,
                "---- MODULE F1_AtomVsInt_StrVsInt ----\nEXTENDS Integers\nCONSTANT m1\nVARIABLE y\nInit == y = 0\nNext == y' = y\nInv == ~([k \\in {m1} |-> \"a\"] = [k \\in {1} |-> 1])\n====\n",
                "CONSTANT m1 = m1\nINIT Init\nNEXT Next\nINVARIANT Inv\n",
            ),
            (
                "F2_Int1VsInt2_SetPredVsStr",
                75,
                "---- MODULE F2_Int1VsInt2_SetPredVsStr ----\nEXTENDS Integers\nVARIABLE y\nInit == y = 0\nNext == y' = y\nInv == ~([k \\in {1} |-> {j \\in 1..5000000 : j > 0}] = [k \\in {2} |-> \"a\"])\n====\n",
                "INIT Init\nNEXT Next\nINVARIANT Inv\n",
            ),
            (
                "F3_Int2_3_vs_1_3_StrVsInt",
                0,
                "---- MODULE F3_Int2_3_vs_1_3_StrVsInt ----\nEXTENDS Integers\nVARIABLE y\nInit == y = 0\nNext == y' = y\nInv == ~([k \\in {2, 3} |-> \"a\"] = [k \\in {1, 3} |-> 1])\n====\n",
                "INIT Init\nNEXT Next\nINVARIANT Inv\n",
            ),
            (
                "N7e_FuncAtomKeyVsIntKey_SetPredVal",
                75,
                "---- MODULE N7e_FuncAtomKeyVsIntKey_SetPredVal ----\nEXTENDS Integers\nCONSTANT m1\nVARIABLE y\nInit == y = 0\nNext == y' = y\nInv == ~(<<[k \\in {m1} |-> {j \\in 1..5000000 : j > 0}], 1>> = <<[k \\in {1} |-> \"a\"], 2>>)\n====\n",
                "CONSTANT m1 = m1\nINIT Init\nNEXT Next\nINVARIANT Inv\n",
            ),
            (
                "T8_NestedSetPredAndTypeErr",
                75,
                "---- MODULE T8_NestedSetPredAndTypeErr ----\nEXTENDS Integers\nVARIABLE y\nInit == y = 0\nNext == y' = y\nInv == ~(<<<<{k \\in 1..5000000 : k > 0}, 1>>, 1>> = <<\"a\", 2>>)\n====\n",
                "INIT Init\nNEXT Next\nINVARIANT Inv\n",
            ),
            (
                "A8_TupleAtomFuncDomMismatch",
                75,
                "---- MODULE A8_TupleAtomFuncDomMismatch ----\nEXTENDS Integers\nCONSTANT m1, m2, m3\nVARIABLE y\nInit == y = 0\nNext == y' = y\nInv == ~(<<[k \\in {m1, m2} |-> \"a\"], 1>> = <<[k \\in {m1, m3} |-> 1], 2>>)\n====\n",
                "CONSTANT m1 = m1\nCONSTANT m2 = m2\nCONSTANT m3 = m3\nINIT Init\nNEXT Next\nINVARIANT Inv\n",
            ),
            // Iter19f: early value-mismatch before unenumerable SetPred + controls
            (
                "P4_FuncValMismatchBeforeSetPred",
                75,
                "---- MODULE P4_FuncValMismatchBeforeSetPred ----\nEXTENDS Integers\nVARIABLE y\nInit == y = 0\nNext == y' = y\nInv == ~([k \\in {1, 2} |-> IF k = 1 THEN 1 ELSE {j \\in 1..5000000 : j > 0}] = [k \\in {1, 2} |-> IF k = 1 THEN 2 ELSE \"a\"])\n====\n",
                "INIT Init\nNEXT Next\nINVARIANT Inv\n",
            ),
            (
                "P5_AtomFuncValMismatchBeforeSetPred",
                75,
                "---- MODULE P5_AtomFuncValMismatchBeforeSetPred ----\nEXTENDS Integers\nCONSTANT m1, m2\nVARIABLE y\nInit == y = 0\nNext == y' = y\nInv == ~([k \\in {m1, m2} |-> IF k = m1 THEN 1 ELSE {j \\in 1..5000000 : j > 0}] = [k \\in {m1, m2} |-> IF k = m1 THEN 2 ELSE \"a\"])\n====\n",
                "CONSTANT m1 = m1\nCONSTANT m2 = m2\nINIT Init\nNEXT Next\nINVARIANT Inv\n",
            ),
            (
                "P6_RecValMismatchBeforeSetPred",
                75,
                "---- MODULE P6_RecValMismatchBeforeSetPred ----\nEXTENDS Integers\nVARIABLE y\nInit == y = 0\nNext == y' = y\nInv == ~([a |-> 1, b |-> {j \\in 1..5000000 : j > 0}] = [a |-> 2, b |-> \"a\"])\n====\n",
                "INIT Init\nNEXT Next\nINVARIANT Inv\n",
            ),
            (
                "P7_SeqValMismatchBeforeSetPred",
                75,
                "---- MODULE P7_SeqValMismatchBeforeSetPred ----\nEXTENDS Integers\nVARIABLE y\nInit == y = 0\nNext == y' = y\nInv == ~(<<1, {j \\in 1..5000000 : j > 0}>> = <<2, \"a\">>)\n====\n",
                "INIT Init\nNEXT Next\nINVARIANT Inv\n",
            ),
            (
                "P10_RecDiffShapeValMismatchBeforeDiffKeySetPred",
                75,
                "---- MODULE P10_RecDiffShapeValMismatchBeforeDiffKeySetPred ----\nEXTENDS Integers\nVARIABLE y\nInit == y = 0\nNext == y' = y\nInv == ~([a |-> 1, b |-> {j \\in 1..5000000 : j > 0}] = [a |-> 2, c |-> \"x\"])\n====\n",
                "INIT Init\nNEXT Next\nINVARIANT Inv\n",
            ),
            (
                "P22_LazyFuncSeqKeyMismatchBeforeSetPred",
                75,
                "---- MODULE P22_LazyFuncSeqKeyMismatchBeforeSetPred ----\nEXTENDS Integers\nVARIABLE y\nInit == y = 0\nNext == y' = y\nInv == ~([k \\in {<<1>>, <<2>>} |-> IF k = <<1>> THEN 1 ELSE {j \\in 1..5000000 : j > 0}] = [k \\in {<<1>>, <<2>>} |-> IF k = <<1>> THEN 2 ELSE \"a\"])\n====\n",
                "INIT Init\nNEXT Next\nINVARIANT Inv\n",
            ),
            (
                "P23_TupleNestedFuncValMismatchBeforeSetPred",
                75,
                "---- MODULE P23_TupleNestedFuncValMismatchBeforeSetPred ----\nEXTENDS Integers\nVARIABLE y\nInit == y = 0\nNext == y' = y\nInv == ~(<<[k \\in {1, 2} |-> IF k = 1 THEN 1 ELSE {j \\in 1..5000000 : j > 0}], 1>> = <<[k \\in {1, 2} |-> IF k = 1 THEN 2 ELSE \"a\"], 2>>)\n====\n",
                "INIT Init\nNEXT Next\nINVARIANT Inv\n",
            ),
            (
                "N6_Seq_Vs_1BasedFunc_SP_Second",
                75,
                "---- MODULE N6_Seq_Vs_1BasedFunc_SP_Second ----\nEXTENDS Integers\nVARIABLE y\nInit == y = 0\nNext == y' = y\nInv == ~(<<99, {k \\in 1..5000000 : k > 0}>> = [k \\in {1, 2} |-> k])\n====\n",
                "INIT Init\nNEXT Next\nINVARIANT Inv\n",
            ),
            (
                "N6_Rec_SP2_SameType1",
                75,
                "---- MODULE N6_Rec_SP2_SameType1 ----\nEXTENDS Integers\nVARIABLE y\nInit == y = 0\nNext == y' = y\nInv == ~([a |-> 99, b |-> {k \\in 1..5000000 : k > 0}] = [a |-> 1, b |-> 2])\n====\n",
                "INIT Init\nNEXT Next\nINVARIANT Inv\n",
            ),
            (
                "N6_Func_SP2_SameType1",
                75,
                "---- MODULE N6_Func_SP2_SameType1 ----\nEXTENDS Integers\nVARIABLE y\nInit == y = 0\nNext == y' = y\nInv == ~([k \\in {1, 2} |-> IF k = 1 THEN 99 ELSE {j \\in 1..5000000 : j > 0}] = [k \\in {1, 2} |-> k])\n====\n",
                "INIT Init\nNEXT Next\nINVARIANT Inv\n",
            ),
            (
                "N6_AtomFunc_SP2_SameType1",
                75,
                "---- MODULE N6_AtomFunc_SP2_SameType1 ----\nEXTENDS Integers\nCONSTANT m1, m2\nVARIABLE y\nInit == y = 0\nNext == y' = y\nInv == ~([k \\in {m1, m2} |-> IF k = m1 THEN 99 ELSE {j \\in 1..5000000 : j > 0}] = [k \\in {m1, m2} |-> 1])\n====\n",
                "CONSTANT m1 = m1\nCONSTANT m2 = m2\nINIT Init\nNEXT Next\nINVARIANT Inv\n",
            ),
            (
                "P4_TypeErrAfterMismatch",
                0,
                "---- MODULE P4_TypeErrAfterMismatch ----\nEXTENDS Integers\nVARIABLE y\nInit == y = 0\nNext == y' = y\nInv == ~([k \\in {1, 2} |-> IF k = 1 THEN 1 ELSE \"a\"] = [k \\in {1, 2} |-> IF k = 1 THEN 2 ELSE 1])\n====\n",
                "INIT Init\nNEXT Next\nINVARIANT Inv\n",
            ),
            (
                "P4_EmptySetPredAfterMismatch",
                0,
                "---- MODULE P4_EmptySetPredAfterMismatch ----\nEXTENDS Integers\nVARIABLE y\nInit == y = 0\nNext == y' = y\nInv == ~([k \\in {1, 2} |-> IF k = 1 THEN 1 ELSE {j \\in 1..5000000 : j < 0}] = [k \\in {1, 2} |-> IF k = 1 THEN 2 ELSE \"a\"])\n====\n",
                "INIT Init\nNEXT Next\nINVARIANT Inv\n",
            ),
            (
                "CompatSP_Seq_AfterValMismatch",
                0,
                "---- MODULE CompatSP_Seq_AfterValMismatch ----\nEXTENDS Integers\nVARIABLE y\nInit == y = 0\nNext == y' = y\nInv == ~(<<1, {k \\in 1..5000000 : k > 0}>> = <<2, {k \\in 1..5000000 : k > 1}>>)\n====\n",
                "INIT Init\nNEXT Next\nINVARIANT Inv\n",
            ),
        ] {
            let pw = tmp.join(name);
            fs::create_dir_all(&pw).unwrap();
            let ptla = pw.join(format!("{name}.tla"));
            let pcfg = pw.join(format!("{name}.cfg"));
            fs::write(&ptla, tla_src).unwrap();
            fs::write(&pcfg, cfg_src).unwrap();
            let hir_rc = super::run_check_mode(
                &hir_wrapper,
                &[
                    "-deadlock".to_owned(),
                    "-workers".to_owned(),
                    "1".to_owned(),
                    "-config".to_owned(),
                    pcfg.to_string_lossy().into_owned(),
                    ptla.to_string_lossy().into_owned(),
                ],
            );
            assert_eq!(hir_rc, expected_rc, "{name} HIR expected rc={expected_rc}");
            let pbin =
                super::ensure_aot_binary(&pw, name, &[], Some(&cache_dir), Some(&root), false)
                    .unwrap_or_else(|e| {
                        panic!("ensure_aot_binary({name}) failed: {}", e.into_message())
                    });
            let aot_out = Command::new(&pbin)
                .current_dir(&pw)
                .args([
                    "-deadlock",
                    "-workers",
                    "1",
                    "-config",
                    &pcfg.to_string_lossy(),
                    &ptla.to_string_lossy(),
                ])
                .output()
                .unwrap();
            assert_eq!(
                aot_out.status.code(),
                Some(expected_rc),
                "{name} AOT expected rc={expected_rc}:\n{}\n{}",
                String::from_utf8_lossy(&aot_out.stdout),
                String::from_utf8_lossy(&aot_out.stderr)
            );
        }
    }

    #[cfg(not(eistla_bazel))]
    #[test]
    #[allow(clippy::too_many_lines)]
    fn f6_iter20_bugs_1_to_4_and_siblings_hir_and_aot_parity() {
        use std::fs;
        use std::process::Command;

        let manifest_dir = PathBuf::from(env!("CARGO_MANIFEST_DIR"));
        let root = manifest_dir
            .ancestors()
            .nth(2)
            .expect("workspace root")
            .to_path_buf();
        let tmp_guard = super::TempDirGuard::create("eistla_aot_f6_iter20").expect("temp dir");
        let tmp = tmp_guard.path();
        let cache_dir = tmp.join("cache");
        fs::create_dir_all(&cache_dir).unwrap();

        let hir_wrapper = super::WrapperFlags {
            aot: false,
            no_cache: false,
            cache_dir: None,
            eistla_root: None,
            modules: Vec::new(),
            extern_modules: Vec::new(),
        };

        for (name, expected_rc, tla_src, cfg_src) in [
            (
                "ItemA_OverrideMismatchBeforeOverrideSP",
                75,
                "---- MODULE ItemA_OverrideMismatchBeforeOverrideSP ----\nEXTENDS Integers\nVARIABLE x\nInit == x = 0\nNext == x' = x\nInv == ~([[k \\in 1..5000000 |-> k] EXCEPT ![1] = 99, ![2] = {j \\in 1..5000000 : j > 0}] = [[k \\in 1..5000000 |-> k] EXCEPT ![1] = 88, ![2] = \"a\"])\n====\n",
                "INIT Init\nNEXT Next\nINVARIANT Inv\n",
            ),
            (
                "ItemA_NonConstValMismatchBeforeSP",
                75,
                "---- MODULE ItemA_NonConstValMismatchBeforeSP ----\nEXTENDS Integers\nVARIABLE y\nInit == y = 0\nNext == y' = y\nInv == ~([k \\in 1..5000000 |-> IF k = 1 THEN 99 ELSE {j \\in 1..5000000 : j > 0}] = [k \\in 1..5000000 |-> IF k = 1 THEN 88 ELSE \"a\"])\n====\n",
                "INIT Init\nNEXT Next\nINVARIANT Inv\n",
            ),
            (
                "ItemA_StateVar_NonConst_5M_ValMismatchBeforeSP",
                75,
                "---- MODULE ItemA_StateVar_NonConst_5M_ValMismatchBeforeSP ----\nEXTENDS Integers\nVARIABLE y\nInit == y = [k \\in 1..5000000 |-> IF k = 1 THEN 99 ELSE {j \\in 1..5000000 : j > 0}]\nNext == y' = y\nInv == ~(y = [k \\in 1..5000000 |-> IF k = 1 THEN 88 ELSE \"a\"])\n====\n",
                "INIT Init\nNEXT Next\nINVARIANT Inv\n",
            ),
            (
                "OneConst_OneNonConst_5M",
                75,
                "---- MODULE OneConst_OneNonConst_5M ----\nEXTENDS Integers\nVARIABLE x\nInit == x = 0\nNext == x' = x\nInv == ~([[k \\in 1..5000000 |-> 1] EXCEPT ![1] = 99] = [[k \\in 1..5000000 |-> IF k = 1 THEN 88 ELSE \"a\"] EXCEPT ![2] = {j \\in 1..5000000 : j > 0}])\n====\n",
                "INIT Init\nNEXT Next\nINVARIANT Inv\n",
            ),
            (
                "DiffDom_NonConstSP_5M",
                75,
                "---- MODULE DiffDom_NonConstSP_5M ----\nEXTENDS Integers\nVARIABLE x\nInit == x = 0\nNext == x' = x\nInv == ~([k \\in 1..5000000 |-> IF k = 1 THEN 99 ELSE {j \\in 1..5000000 : j > 0}] = [k \\in 1..5000001 |-> k])\n====\n",
                "INIT Init\nNEXT Next\nINVARIANT Inv\n",
            ),
            (
                "DiffDom_ConstSP",
                75,
                "---- MODULE DiffDom_ConstSP ----\nEXTENDS Integers\nVARIABLE x\nInit == x = 0\nNext == x' = x\nInv == ~([k \\in 1..5000000 |-> {j \\in 1..5000000 : j > 0}] = [k \\in 1..5000001 |-> 1])\n====\n",
                "INIT Init\nNEXT Next\nINVARIANT Inv\n",
            ),
            (
                "Tuple_Mismatch_Before_LazyFuncConstSP",
                75,
                "---- MODULE Tuple_Mismatch_Before_LazyFuncConstSP ----\nEXTENDS Integers\nVARIABLE x\nInit == x = 0\nNext == x' = x\nInv == ~(<<1, [k \\in 1..5000000 |-> {j \\in 1..5000000 : j > 0}]>> = <<2, \"a\">>)\n====\n",
                "INIT Init\nNEXT Next\nINVARIANT Inv\n",
            ),
            (
                "MV_vs_LF_SP",
                75,
                "---- MODULE MV_vs_LF_SP ----\nEXTENDS Integers\nCONSTANT m1\nVARIABLE x\nInit == x = 0\nNext == x' = x\nInv == ~([k \\in 1..5 |-> {j \\in 1..5000000 : j > 0}] = m1)\n====\n",
                "CONSTANT m1 = m1\nINIT Init\nNEXT Next\nINVARIANT Inv\n",
            ),
            (
                "ItemA_Control_TypeErr",
                0,
                "---- MODULE ItemA_Control_TypeErr ----\nEXTENDS Integers\nVARIABLE x\nInit == x = 0\nNext == x' = x\nInv == ~([k \\in 1..5000000 |-> IF k = 1 THEN 99 ELSE 1] = [k \\in 1..5000000 |-> IF k = 1 THEN 88 ELSE \"a\"])\n====\n",
                "INIT Init\nNEXT Next\nINVARIANT Inv\n",
            ),
            (
                "ItemA_Control_EmptySP",
                0,
                "---- MODULE ItemA_Control_EmptySP ----\nEXTENDS Integers\nVARIABLE x\nInit == x = 0\nNext == x' = x\nInv == ~([[k \\in 1..5000000 |-> k] EXCEPT ![1] = 99, ![2] = {j \\in 1..5000000 : j < 0}] = [[k \\in 1..5000000 |-> k] EXCEPT ![1] = 88, ![2] = \"a\"])\n====\n",
                "INIT Init\nNEXT Next\nINVARIANT Inv\n",
            ),
            (
                "ItemA_Control_CompatSP",
                0,
                "---- MODULE ItemA_Control_CompatSP ----\nEXTENDS Integers\nVARIABLE x\nInit == x = 0\nNext == x' = x\nInv == ~([[k \\in 1..5000000 |-> k] EXCEPT ![1] = 99, ![2] = {j \\in 1..5000000 : j > 0}] = [[k \\in 1..5000000 |-> k] EXCEPT ![1] = 88, ![2] = {j \\in 1..5000000 : j > 1}])\n====\n",
                "INIT Init\nNEXT Next\nINVARIANT Inv\n",
            ),
            (
                "LF_Sub12_State_Equal",
                0,
                "---- MODULE LF_Sub12_State_Equal ----\nEXTENDS Integers\nVARIABLE x\nInit == x = 0\nNext == x' = x\nInv == (x = 0) /\\ ([S \\in SUBSET (1..12) |-> S] = [S \\in SUBSET (1..12) |-> S \\cup {}])\n====\n",
                "INIT Init\nNEXT Next\nINVARIANT Inv\n",
            ),
            (
                "LF_Sub25_State_Unequal",
                0,
                "---- MODULE LF_Sub25_State_Unequal ----\nEXTENDS Integers\nVARIABLE x\nInit == x = 0\nNext == x' = x\nInv == (x = 0) /\\ ~([S \\in SUBSET (1..25) |-> S] = [S \\in SUBSET (1..25) |-> S \\cup {1}])\n====\n",
                "INIT Init\nNEXT Next\nINVARIANT Inv\n",
            ),
            (
                "Sub25_ExceptNonConst",
                0,
                "---- MODULE Sub25_ExceptNonConst ----\nEXTENDS Integers\nVARIABLE x\nInit == x = 0\nNext == x' = x\nInv == ~([[S \\in SUBSET (1..25) |-> S] EXCEPT ![{1}] = {2}] = [[S \\in SUBSET (1..25) |-> S] EXCEPT ![{1}] = {3}])\n====\n",
                "INIT Init\nNEXT Next\nINVARIANT Inv\n",
            ),
            (
                "Sub31_ConstEq",
                75,
                "---- MODULE Sub31_ConstEq ----\nEXTENDS Integers\nVARIABLE x\nInit == x = 0\nNext == x' = x\nInv == ([S \\in SUBSET (1..31) |-> 1] = [S \\in SUBSET (1..31) |-> 1])\n====\n",
                "INIT Init\nNEXT Next\nINVARIANT Inv\n",
            ),
            (
                "Sub31_Uneq",
                75,
                "---- MODULE Sub31_Uneq ----\nEXTENDS Integers\nVARIABLE x\nInit == x = 0\nNext == x' = x\nInv == ~([S \\in SUBSET (1..31) |-> S] = [S \\in SUBSET (1..31) |-> S \\cup {1}])\n====\n",
                "INIT Init\nNEXT Next\nINVARIANT Inv\n",
            ),
            (
                "ItemB_CrossEmpty_SetPred",
                75,
                "---- MODULE ItemB_CrossEmpty_SetPred ----\nEXTENDS Integers\nVARIABLE x\nInit == x = 0\nNext == x' = x\nInv == ~(({1} \\X {} \\X {j \\in 1..5000000 : j > 0}) = ({2} \\X {3}))\n====\n",
                "INIT Init\nNEXT Next\nINVARIANT Inv\n",
            ),
            (
                "ItemB_RecSetEmpty_SetPred",
                75,
                "---- MODULE ItemB_RecSetEmpty_SetPred ----\nEXTENDS Integers\nVARIABLE x\nInit == x = 0\nNext == x' = x\nInv == ~([a : {}, b : {j \\in 1..5000000 : j > 0}] = [a : {1}, c : {2}])\n====\n",
                "INIT Init\nNEXT Next\nINVARIANT Inv\n",
            ),
            (
                "CrossEmpty_NestedSetPred",
                75,
                "---- MODULE CrossEmpty_NestedSetPred ----\nEXTENDS Integers\nVARIABLE x\nInit == x = 0\nNext == x' = x\nInv == ~(({<<1, {j \\in 1..5000000 : j > 0}>>} \\X {}) = {})\n====\n",
                "INIT Init\nNEXT Next\nINVARIANT Inv\n",
            ),
            (
                "RecSetEmpty_NestedSetPred",
                75,
                "---- MODULE RecSetEmpty_NestedSetPred ----\nEXTENDS Integers\nVARIABLE x\nInit == x = 0\nNext == x' = x\nInv == ~([a : {<<1, {j \\in 1..5000000 : j > 0}>>}, b : {}] = {})\n====\n",
                "INIT Init\nNEXT Next\nINVARIANT Inv\n",
            ),
            (
                "EmptyXNat_Control",
                0,
                "---- MODULE EmptyXNat_Control ----\nEXTENDS Integers\nVARIABLE x\nInit == x = 0\nNext == x' = x\nInv == ({} \\X Nat) = {}\n====\n",
                "INIT Init\nNEXT Next\nINVARIANT Inv\n",
            ),
            (
                "EmptyXEmptySP_Control",
                0,
                "---- MODULE EmptyXEmptySP_Control ----\nEXTENDS Integers\nVARIABLE x\nInit == x = 0\nNext == x' = x\nInv == ({} \\X {j \\in 1..5000000 : j < 0}) = {} /\\ [a : {}, b : {j \\in 1..5000000 : j < 0}] = {}\n====\n",
                "INIT Init\nNEXT Next\nINVARIANT Inv\n",
            ),
            (
                "FuncSet_Inf_vs_SetPred",
                75,
                "---- MODULE FuncSet_Inf_vs_SetPred ----\nEXTENDS Integers\nVARIABLE x\nInit == x = 0\nNext == x' = x\nInv == ~([{1} -> Nat] = [{2} -> {j \\in 1..5000000 : j > 0}])\n====\n",
                "INIT Init\nNEXT Next\nINVARIANT Inv\n",
            ),
            (
                "FuncSet_SPInsideDom_vs_EmptyDom_EmptyCodom",
                75,
                "---- MODULE FuncSet_SPInsideDom_vs_EmptyDom_EmptyCodom ----\nEXTENDS Integers\nVARIABLE x\nInit == x = 0\nNext == x' = x\nInv == ~([{<<1, {j \\in 1..5000000 : j > 0}>>} -> {}] = [{} -> {}])\n====\n",
                "INIT Init\nNEXT Next\nINVARIANT Inv\n",
            ),
            (
                "FuncSet_1Empty_Eq_2Empty",
                151,
                "---- MODULE FuncSet_1Empty_Eq_2Empty ----\nEXTENDS Integers\nVARIABLE x\nInit == x = 0\nNext == x' = x\nInv == ([{1} -> {}] = [{2} -> {}])\n====\n",
                "INIT Init\nNEXT Next\nINVARIANT Inv\n",
            ),
            (
                "Subset25_vs_NestedSetPred",
                75,
                "---- MODULE Subset25_vs_NestedSetPred ----\nEXTENDS Integers\nVARIABLE x\nInit == x = 0\nNext == x' = x\nInv == ~(SUBSET (1..25) = {<<1, {j \\in 1..5000000 : j > 0}>>})\n====\n",
                "INIT Init\nNEXT Next\nINVARIANT Inv\n",
            ),
            (
                "In_TupSP_In_Empty",
                75,
                "---- MODULE In_TupSP_In_Empty ----\nEXTENDS Integers\nVARIABLE x\nInit == x = 0\nNext == x' = x\nInv == <<1, {j \\in 1..5000000 : j > 0}>> \\in {}\n====\n",
                "INIT Init\nNEXT Next\nINVARIANT Inv\n",
            ),
            (
                "In_Tup_EmptyXSP",
                75,
                "---- MODULE In_Tup_EmptyXSP ----\nEXTENDS Integers\nVARIABLE x\nInit == x = 0\nNext == x' = x\nInv == <<1, 2>> \\in ({} \\X {j \\in 1..5000000 : j > 0})\n====\n",
                "INIT Init\nNEXT Next\nINVARIANT Inv\n",
            ),
            (
                "Subseteq_EmptyXSP",
                75,
                "---- MODULE Subseteq_EmptyXSP ----\nEXTENDS Integers\nVARIABLE x\nInit == x = 0\nNext == x' = x\nInv == ({} \\X {j \\in 1..5000000 : j > 0}) \\subseteq {}\n====\n",
                "INIT Init\nNEXT Next\nINVARIANT Inv\n",
            ),
            (
                "Subseteq_FS_1Empty_SP2",
                75,
                "---- MODULE Subseteq_FS_1Empty_SP2 ----\nEXTENDS Integers\nVARIABLE x\nInit == x = 0\nNext == x' = x\nInv == [{1} -> {}] \\subseteq [{j \\in 1..5000000 : j > 0} -> {2}]\n====\n",
                "INIT Init\nNEXT Next\nINVARIANT Inv\n",
            ),
            (
                "Intersect_Empty_CrossSP",
                75,
                "---- MODULE Intersect_Empty_CrossSP ----\nEXTENDS Integers\nVARIABLE x\nInit == x = 0\nNext == x' = x\nInv == ({} \\cap ({<<1, {j \\in 1..5000000 : j > 0}>>} \\X {})) = {}\n====\n",
                "INIT Init\nNEXT Next\nINVARIANT Inv\n",
            ),
        ] {
            let pw = tmp.join(name);
            fs::create_dir_all(&pw).unwrap();
            let ptla = pw.join(format!("{name}.tla"));
            let pcfg = pw.join(format!("{name}.cfg"));
            fs::write(&ptla, tla_src).unwrap();
            fs::write(&pcfg, cfg_src).unwrap();
            let hir_rc = super::run_check_mode(
                &hir_wrapper,
                &[
                    "-deadlock".to_owned(),
                    "-workers".to_owned(),
                    "1".to_owned(),
                    "-config".to_owned(),
                    pcfg.to_string_lossy().into_owned(),
                    ptla.to_string_lossy().into_owned(),
                ],
            );
            assert_eq!(hir_rc, expected_rc, "{name} HIR expected rc={expected_rc}");
            let pbin =
                super::ensure_aot_binary(&pw, name, &[], Some(&cache_dir), Some(&root), false)
                    .unwrap_or_else(|e| {
                        panic!("ensure_aot_binary({name}) failed: {}", e.into_message())
                    });
            let aot_out = Command::new(&pbin)
                .current_dir(&pw)
                .args([
                    "-deadlock",
                    "-workers",
                    "1",
                    "-config",
                    &pcfg.to_string_lossy(),
                    &ptla.to_string_lossy(),
                ])
                .output()
                .unwrap();
            assert_eq!(
                aot_out.status.code(),
                Some(expected_rc),
                "{name} AOT expected rc={expected_rc}:\n{}\n{}",
                String::from_utf8_lossy(&aot_out.stdout),
                String::from_utf8_lossy(&aot_out.stderr)
            );
        }
    }
}
