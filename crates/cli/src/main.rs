//! `eistla` CLI entrypoint: TLC-compatible model checker with instant HIR
//! interpreter, cached AOT Rust compilation (`--aot` / `build`), codegen, and
//! distributed Stern–Dill BFS.

mod aot;

fn main() {
    let raw_args: Vec<String> = std::env::args().skip(1).collect();
    std::process::exit(aot::run_main(&raw_args));
}
