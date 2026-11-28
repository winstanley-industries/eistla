//! Ahead-of-time TLA+-to-Rust compiler CLI (`eistla_codegen`).
//!
//! Invoked by Bazel `tla_spec_binary`:
//! `eistla_codegen --spec <path> --out <out_path> [--module <path>...] [--extern-module <name>...]`

use std::collections::HashMap;
use std::fs;
use std::path::{Path, PathBuf};
use std::time::{SystemTime, UNIX_EPOCH};

use eistla_codegen::{EmitOptions, emit_rust_spec};
use eistla_sema::load_module_graph;

struct TempDirGuard(PathBuf);

impl TempDirGuard {
    fn create() -> Result<Self, String> {
        let nanos = SystemTime::now()
            .duration_since(UNIX_EPOCH)
            .map_or(0, |d| d.as_nanos());
        let dir = std::env::temp_dir().join(format!(
            "eistla_codegen_stage_{}_{}",
            std::process::id(),
            nanos
        ));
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

fn next_flag_value(args: &[String], i: &mut usize, flag: &str) -> Result<String, String> {
    *i += 1;
    args.get(*i)
        .cloned()
        .ok_or_else(|| format!("missing value for `{flag}`"))
}

struct CodegenArgs {
    help: bool,
    spec: Option<PathBuf>,
    out: Option<PathBuf>,
    modules: Vec<PathBuf>,
    extern_modules: Vec<String>,
}

fn non_empty_val(raw: &str, flag: &str) -> Result<String, String> {
    if raw.is_empty() {
        return Err(format!("empty value for `{flag}`"));
    }
    Ok(raw.to_owned())
}

fn parse_args(args: &[String]) -> Result<CodegenArgs, String> {
    let mut spec: Option<PathBuf> = None;
    let mut out: Option<PathBuf> = None;
    let mut modules = Vec::new();
    let mut extern_modules = Vec::new();

    let mut i = 0usize;
    while i < args.len() {
        let arg = &args[i];
        match arg.as_str() {
            "-h" | "--help" => {
                return Ok(CodegenArgs {
                    help: true,
                    spec: None,
                    out: None,
                    modules: Vec::new(),
                    extern_modules: Vec::new(),
                });
            }
            "--spec" => {
                spec = Some(PathBuf::from(next_flag_value(args, &mut i, "--spec")?));
            }
            "--out" | "-o" => {
                out = Some(PathBuf::from(next_flag_value(args, &mut i, arg)?));
            }
            "--module" => {
                modules.push(PathBuf::from(next_flag_value(args, &mut i, "--module")?));
            }
            "--extern-module" => {
                extern_modules.push(next_flag_value(args, &mut i, "--extern-module")?);
            }
            _ if arg.starts_with("--spec=") => {
                spec = Some(PathBuf::from(non_empty_val(&arg[7..], "--spec")?));
            }
            _ if arg.starts_with("--out=") || arg.starts_with("-o=") => {
                let (pfx, flag) = if arg.starts_with("--out=") {
                    ("--out=", "--out")
                } else {
                    ("-o=", "-o")
                };
                out = Some(PathBuf::from(non_empty_val(&arg[pfx.len()..], flag)?));
            }
            _ if arg.starts_with("--module=") => {
                modules.push(PathBuf::from(non_empty_val(&arg[9..], "--module")?));
            }
            _ if arg.starts_with("--extern-module=") => {
                extern_modules.push(non_empty_val(&arg[16..], "--extern-module")?);
            }
            other => return Err(format!("unrecognized argument `{other}`")),
        }
        i += 1;
    }

    if spec.is_none() {
        return Err("missing required `--spec` argument".to_owned());
    }
    if out.is_none() {
        return Err("missing required `--out` argument".to_owned());
    }
    Ok(CodegenArgs {
        help: false,
        spec,
        out,
        modules,
        extern_modules,
    })
}

fn stage_file(
    stage_dir: &Path,
    src: &Path,
    staged: &mut HashMap<String, PathBuf>,
) -> Result<String, String> {
    let file_name = src
        .file_name()
        .and_then(|s| s.to_str())
        .ok_or_else(|| format!("invalid file name for {}", src.display()))?
        .to_owned();

    if let Some(prev) = staged.get(&file_name) {
        if prev != src {
            return Err(format!(
                "duplicate staged module filename `{file_name}`: {} vs {}",
                prev.display(),
                src.display()
            ));
        }
        return Ok(file_name);
    }

    let dst = stage_dir.join(&file_name);
    fs::copy(src, &dst)
        .map_err(|e| format!("failed to copy {} to {}: {e}", src.display(), dst.display()))?;
    staged.insert(file_name.clone(), src.to_path_buf());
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

fn run(raw_args: &[String]) -> Result<(), String> {
    let args = parse_args(raw_args)?;
    if args.help {
        println!(
            "USAGE:\n  eistla_codegen --spec <path> --out <out_path> [--module <path>...] [--extern-module <name>...]"
        );
        return Ok(());
    }
    let spec_path = args.spec.expect("required --spec");
    let out_path = args.out.expect("required --out");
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
        load_module_graph(&work_dir, root_module, &extern_refs)
            .map_err(|err| format!("failed to compile {}: {err}", spec_path.display()))?
    } else {
        let stage = TempDirGuard::create()?;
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
        load_module_graph(stage.path(), &root_module, &extern_refs)
            .map_err(|err| format!("failed to compile {}: {err}", spec_path.display()))?
    };

    let rust_src = emit_rust_spec(&spec, &EmitOptions::default());

    if let Some(parent) = out_path.parent().filter(|p| !p.as_os_str().is_empty()) {
        fs::create_dir_all(parent)
            .map_err(|e| format!("failed to create output dir {}: {e}", parent.display()))?;
    }
    fs::write(&out_path, rust_src)
        .map_err(|e| format!("failed to write {}: {e}", out_path.display()))?;

    Ok(())
}

fn main() {
    let raw_args: Vec<String> = std::env::args().skip(1).collect();
    if let Err(err) = run(&raw_args) {
        eprintln!("eistla_codegen: {err}");
        std::process::exit(1);
    }
}
