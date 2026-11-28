# EisTLA

A fast, drop-in native Rust TLA+ compiler, parallel runtime, and distributed BFS model checker — built for both **Cargo** and **Bazel (Bzlmod)**.

EisTLA is built around four pillars:

1. **100% TLC Equivalence**: Drop-in `.tla` / `.cfg` compatibility, matching official TLC v1.7.4 semantics, CLI flags, exit codes, violation reporting, `-tool` mode, and shortest counterexample traces — backed by a built-in differential `--//tla:engine=both` parity harness.
2. **Fast Evaluation *and* Compilation**: Compiles once per `.tla` module graph and binds arbitrary `.cfg` files at startup (<5 ms), avoiding per-config recompilation. Generated spec binaries compile quickly (`-C opt-level=2 -C codegen-units=32`), and an instant HIR interpreter handles interactive edits immediately.
3. **Single-Host & Linear-Scaling Distributed BFS**: Lock-free sharded 128-bit state fingerprinting (`FpSet128` — eliminating TLC's 64-bit birthday-bound collision risk), `SYMMETRY` canonicalization, Tarjan SCC liveness checking, and Stern–Dill owner-partitioned distributed BFS over `tonic` gRPC with cross-node shortest trace reconstruction.
4. **Bazel and Cargo Native**: Use `cargo install` / `eistla` directly, or add `eistla` via Bzlmod (`//tla:defs.bzl` exporting `tlc_test`, `tla_test`, and `tla_spec_binary`).

---

## Quickstart (Cargo)

Build and install from a local checkout:

```sh
cargo install --path crates/cli
```

Run a model with the instant interpreter (drop-in TLC flags):

```sh
eistla -workers auto -config examples/TwoPhase.cfg examples/TwoPhase.tla
```

Or compile once per `.tla` graph with cached AOT compilation (`--aot` uses a shared Cargo target cache across specs and reuses the binary across `.cfg` runs; pass `--eistla-root /path/to/eistla` or set `EISTLA_ROOT` if running from outside the checkout):

```sh
eistla --aot -workers auto -config examples/consensus_ok.cfg examples/MCConsensus.tla
```

Build a standalone binary or emit Rust source directly:

```sh
eistla build --spec examples/MCConsensus.tla --out ./mcconsensus_checker
./mcconsensus_checker -config examples/consensus_ok.cfg MCConsensus
./mcconsensus_checker -config examples/consensus_fault.cfg MCConsensus

eistla codegen --spec examples/DieHard.tla --out DieHard.rs
```

### Distributed Cluster Mode (Stern–Dill BFS)

Any `eistla` binary or compiled spec binary can form an owner-partitioned gRPC cluster:

```sh
./mcconsensus_checker --cluster-nodes 127.0.0.1:7000,127.0.0.1:7001,127.0.0.1:7002 --node-id 0 -config examples/consensus_ok.cfg MCConsensus
./mcconsensus_checker --cluster-nodes 127.0.0.1:7000,127.0.0.1:7001,127.0.0.1:7002 --node-id 1 -config examples/consensus_ok.cfg MCConsensus
./mcconsensus_checker --cluster-nodes 127.0.0.1:7000,127.0.0.1:7001,127.0.0.1:7002 --node-id 2 -config examples/consensus_ok.cfg MCConsensus
```

---

## Quickstart (Bazel / Bzlmod)

In your `MODULE.bazel` (using `git_override` or `local_path_override` until published to the Bazel Central Registry):

```starlark
bazel_dep(name = "eistla", version = "0.1.0")

git_override(
    module_name = "eistla",
    remote = "https://github.com/winstanley-industries/eistla.git",
    commit = "<commit-sha>",
)
```

In a `BUILD.bazel`:

```starlark
load("@eistla//tla:defs.bzl", "tla_spec_binary", "tlc_test")

tla_spec_binary(
    name = "two_phase_checker",
    spec = "TwoPhase.tla",
)

tlc_test(
    name = "two_phase",
    compiled = ":two_phase_checker",
    config = "TwoPhase.cfg",
    spec = "TwoPhase.tla",
)
```

Run tests in your project with the native Rust engine, pinned TLC v1.7.4, or differential parity mode:

```sh
bazel test //...
bazel test --@eistla//tla:engine=tlc //...
bazel test --@eistla//tla:engine=both //...
```

---

## Architecture

| Crate | Package | Role |
| --- | --- | --- |
| `crates/ir` | `eistla-ir` | Canonical values, zero-`Drop` arena `AVal`, 128-bit fingerprinting, HIR, evaluation traits |
| `crates/syntax` | `eistla-syntax` | Pure-Rust TLA+ & `.cfg` lexer, AST, and layout-sensitive parser |
| `crates/sema` | `eistla-sema` | Module graph loader, diamond `EXTENDS`/`INSTANCE` resolver, level checker, HIR lowerer |
| `crates/codegen` | `eistla-codegen` | Fast-compiling TLA+-to-Rust code generator (`eistla-codegen`) |
| `crates/runtime` | `eistla-runtime` | Sharded `FpSet128`, `SYMMETRY` closure, parallel BFS, Tarjan SCC liveness, simulator, TLC CLI formatter |
| `crates/cluster` | `eistla-cluster` | Stern–Dill owner-partitioned distributed BFS over `tonic` gRPC + cross-node trace reconstruction |
| `crates/cli` | `eistla-cli` | Unified `eistla` CLI binary (`check`, cached `--aot`, `build`, `codegen`) and compiled binary driver |

---

## Development & Verification

Cargo:

```sh
cargo fmt --all -- --check
cargo clippy --workspace --all-targets -- -D warnings
cargo test --workspace
```

Bazel (developing inside the `eistla` repository):

```sh
bazel ci
bazel format
bazel test --//tla:engine=both //examples/... //tla/testdata/...
```

---

## Roadmap

- **Remaining TLA+ parity edge cases**: `EXTENDS Naturals`/`Integers` enforcement for arithmetic operators, liveness lasso action label fidelity, and remaining higher-order / `INSTANCE` edge cases.
- **SIMD & hardware-accelerated kernels** (precompiled in `eistla-ir` / `eistla-runtime` with zero generated-code compile-time overhead):
  - Hardware AES-round 128-bit fingerprinting (`vaeseq_u8`/`_mm_aesenc_si128`) in `aval.rs`
  - SwissTable-style 16-byte SIMD control groups + batched prefetching in `FpSet128` (`fpset.rs`)
  - SIMD `vtbl`/`pshufb` `SYMMETRY` permutation & multi-permutation hashing
  - Structural sharing / cached sub-value fingerprints across transitions
- **Benchmarks**: Differential parity & compile+run benchmarks against `tlaplus/Examples` (Paxos, Raft, EWD998) alongside TLC, `tlx`, and Manyan, plus multi-node cluster scaling benchmarks.

## License

Apache License, Version 2.0 ([LICENSE](LICENSE)).
