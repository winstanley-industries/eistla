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

use eistla_cli::run_with_parsed;
use eistla_codegen::{EmitOptions, emit_rust_spec};
use eistla_ir::CompiledSpec;
use eistla_runtime::HirEvaluator;
use eistla_runtime::cli::{parse_cli_args, print_early_error};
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
        None | Some("-h" | "--help" | "help") => return Ok(CliMode::Help),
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
        match arg.as_str() {
            "-h" | "--help" => return true,
            "-config"
            | "-workers"
            | "-depth"
            | "-seed"
            | "-fp"
            | "-lncheck"
            | "-metadir"
            | "--cluster-nodes"
            | "--node-id"
            | "--cluster-batch-size" => {
                i += 2;
                continue;
            }
            "-simulate" => {
                if let Some(next) = tlc_args.get(i + 1)
                    && next.contains('=')
                    && !next.starts_with('-')
                {
                    i += 2;
                    continue;
                }
            }
            _ => {}
        }
        i += 1;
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
            _ if arg.starts_with("--extern-module=") => {
                let val = non_empty_eq_value(arg, "--extern-module=")?;
                wrapper.extern_modules.push(val.to_owned());
            }
            // Preserve TLC/cluster value-taking flags atomically so a path or
            // value is never misclassified.
            "-config"
            | "-workers"
            | "-depth"
            | "-seed"
            | "-fp"
            | "-lncheck"
            | "-metadir"
            | "--cluster-nodes"
            | "--node-id"
            | "--cluster-batch-size" => {
                rest.push(arg.clone());
                if let Some(val) = args.get(i + 1) {
                    i += 1;
                    rest.push(val.clone());
                }
            }
            "-simulate" => {
                rest.push(arg.clone());
                if let Some(next) = args.get(i + 1)
                    && next.contains('=')
                    && !next.starts_with('-')
                {
                    i += 1;
                    rest.push(next.clone());
                }
            }
            _ => rest.push(arg.clone()),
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
  eistla [TLC_FLAGS] [--aot] <Module[.tla]>
  eistla check [TLC_FLAGS] [--aot] <Module[.tla]>
  eistla build --spec <Module.tla> [--out <bin>] [--module <Dep.tla>...] [--extern-module <Name>...]
  eistla codegen --spec <Module.tla> --out <out.rs> [--module <Dep.tla>...] [--extern-module <Name>...]

ENGINE & WRAPPER FLAGS:
  --aot                      Compile the module graph to a cached native Rust checker binary
                             (shared Cargo target cache; binds .cfg at startup)
  --cache-dir <dir>          Override AOT cache directory (default: $EISTLA_CACHE_DIR or OS cache)
  --eistla-root <dir>        Override EisTLA source workspace root for AOT path dependencies
  --extern-module <name>     Declare a runtime-loaded extern module (repeatable)
  --no-cache                 Force rebuilding the cached AOT binary even if already cached

TLC & CLUSTER FLAGS:
  -config <file.cfg>         TLC configuration file (default: <Module>.cfg)
  -workers <N|auto|0>        Worker threads (default: 1)
  -deadlock                  Disable deadlock checking
  -simulate [num=N]          Run random simulation traces
  -depth <N>                 Maximum simulation trace depth (default: 100)
  -seed <N>                  RNG seed (default: 1)
  -lncheck <default|final>   Liveness check schedule
  -tool                      Emit TLC -tool machine-readable markers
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

    let work_dir = parsed
        .module_path
        .parent()
        .filter(|p| !p.as_os_str().is_empty())
        .map_or_else(|| PathBuf::from("."), Path::to_path_buf);

    let extern_refs: Vec<&str> = wrapper.extern_modules.iter().map(String::as_str).collect();

    if wrapper.aot {
        let compiled_bin = match ensure_aot_binary(
            &work_dir,
            &parsed.module,
            &extern_refs,
            wrapper.cache_dir.as_deref(),
            wrapper.eistla_root.as_deref(),
            wrapper.no_cache,
        ) {
            Ok(bin) => bin,
            Err(AotError::Spec(msg)) => {
                return print_early_error(parsed.tool_mode, false, &msg);
            }
            Err(AotError::Build(msg)) => {
                return print_aot_build_error(parsed.tool_mode, &msg);
            }
        };

        let status = match Command::new(&compiled_bin).args(tlc_args).status() {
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

    let spec = match eistla_sema::load_module_graph(&work_dir, &parsed.module, &extern_refs) {
        Ok(s) => Arc::new(s),
        Err(err) => {
            return print_early_error(parsed.tool_mode, false, &err.to_string());
        }
    };

    let eval = HirEvaluator::new(Arc::clone(&spec));
    run_with_parsed(parsed, &spec, &eval)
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
        let stage = TempDirGuard::create("eistla_codegen_stage")?;
        let mut staged = HashMap::new();
        let spec_file = stage_file(stage.path(), &spec_path, &mut staged)?;
        let root_module = spec_file
            .strip_suffix(".tla")
            .unwrap_or(&spec_file)
            .to_owned();
        for m in &args.modules {
            let _ = stage_file(stage.path(), m, &mut staged)?;
        }
        let spec_dir = spec_path
            .parent()
            .filter(|p| !p.as_os_str().is_empty())
            .unwrap_or_else(|| Path::new("."));
        stage_spec_siblings(stage.path(), spec_dir, &mut staged)?;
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
        let stage = TempDirGuard::create("eistla_build_stage")?;
        let mut staged = HashMap::new();
        let spec_file = stage_file(stage.path(), &spec_path, &mut staged)?;
        let root_module = spec_file
            .strip_suffix(".tla")
            .unwrap_or(&spec_file)
            .to_owned();
        for m in &args.modules {
            let _ = stage_file(stage.path(), m, &mut staged)?;
        }
        let spec_dir = spec_path
            .parent()
            .filter(|p| !p.as_os_str().is_empty())
            .unwrap_or_else(|| Path::new("."));
        stage_spec_siblings(stage.path(), spec_dir, &mut staged)?;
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

    let mut module_sources: Vec<(String, Vec<u8>)> = Vec::with_capacity(graph.module_names.len());
    for mod_name in &graph.module_names {
        let mod_path = work_dir.join(format!("{mod_name}.tla"));
        let bytes = fs::read(&mod_path).map_err(|err| {
            AotError::Spec(format!("Failed to read {}: {err}", mod_path.display()))
        })?;
        module_sources.push((mod_name.clone(), bytes));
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
    let built_bin = match effective_target {
        Some(triple) => target_dir
            .join(triple)
            .join("release")
            .join(&built_bin_name),
        None => target_dir.join("release").join(&built_bin_name),
    };
    if !built_bin.is_file() {
        return Err(format!(
            "cargo build succeeded but expected binary {} was not produced",
            built_bin.display()
        ));
    }

    install_binary_atomically(&built_bin, cached_bin)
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
}
