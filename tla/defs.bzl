"""Bazel rules for checking TLA+ specifications with TLC or the native EisTLA Rust engine."""

load("@bazel_skylib//lib:shell.bzl", "shell")
load("@rules_rust//rust:defs.bzl", "rust_binary")
load(":private/tlc_test.bzl", _tlc_test = "tlc_test")

_CODEGEN = Label("//crates/codegen:eistla_codegen")
_DEFAULT_ENGINE = Label("//crates/cli:eistla")
_ENGINE_USES_RUST = Label("//tla:engine_uses_rust")
_ENGINE_USES_TLC = Label("//tla:engine_uses_tlc")
_AOT_OPT_0 = Label("//tla:aot_opt_level_0")
_AOT_OPT_1 = Label("//tla:aot_opt_level_1")
_AOT_OPT_2 = Label("//tla:aot_opt_level_2")
_AOT_OPT_3 = Label("//tla:aot_opt_level_3")
_AOT_OPT_S = Label("//tla:aot_opt_level_s")
_AOT_OPT_Z = Label("//tla:aot_opt_level_z")
_JDK = Label("@rules_java//toolchains:remotejdk_21")
_TLA2TOOLS = Label("@tla2tools//file")
_SPEC_BINARY_DEPS = [
    Label("//crates/cli:cli_driver"),
    Label("//crates/cluster"),
    Label("//crates/ir"),
    Label("//crates/runtime"),
    Label("//crates/sema"),
    Label("//crates/syntax"),
]

def tla_spec_binary(
        name,
        spec,
        modules = [],
        extern_modules = [],
        visibility = None,
        testonly = False):
    """Compiles a TLA+ specification into a standalone native Rust model-checker binary.

    Args:
        name: Target name for the generated `rust_binary`.
        spec: Label of the root module's `.tla` file.
        modules: Labels of transitive `.tla` modules imported via `EXTENDS` or `INSTANCE`.
        extern_modules: Module names loaded dynamically at runtime (e.g. `["TraceData"]`).
        visibility: Bazel visibility for the generated binary.
        testonly: Whether the generated targets are testonly.
    """
    gen_name = name + "_gen"
    gen_rs = name + "_gen.rs"

    mod_loop = ""
    if modules:
        mod_srcs = " ".join(["$(execpaths %s)" % m for m in modules])
        mod_loop = "for m in %s; do set -- \"$$@\" --module \"$$m\"; done; " % mod_srcs
    ext_flags = " ".join(["--extern-module " + shell.quote(m) for m in extern_modules])
    ext_part = ("set -- \"$$@\" %s; " % ext_flags) if ext_flags else ""
    cmd = (
        "set -- --spec $(execpath %s) --out $@; " % spec +
        mod_loop +
        ext_part +
        "$(execpath %s) \"$$@\"" % _CODEGEN
    )

    native.genrule(
        name = gen_name,
        srcs = [spec] + modules,
        outs = [gen_rs],
        cmd = cmd,
        testonly = testonly,
        tools = [_CODEGEN],
        visibility = ["//visibility:private"],
    )

    default_opt_level = "1" if testonly else "2"

    rust_binary(
        name = name,
        srcs = [":" + gen_name],
        edition = "2024",
        rustc_flags = select({
            _AOT_OPT_0: ["-C", "opt-level=0"],
            _AOT_OPT_1: ["-C", "opt-level=1"],
            _AOT_OPT_2: ["-C", "opt-level=2"],
            _AOT_OPT_3: ["-C", "opt-level=3"],
            _AOT_OPT_S: ["-C", "opt-level=s"],
            _AOT_OPT_Z: ["-C", "opt-level=z"],
            "//conditions:default": ["-C", "opt-level=" + default_opt_level],
        }) + [
            "-C",
            "codegen-units=32",
        ],
        tags = [
            "noclippy",
            "norustfmt",
        ],
        testonly = testonly,
        visibility = visibility,
        deps = _SPEC_BINARY_DEPS,
    )

def tlc_test(
        name,
        spec,
        config,
        modules = [],
        compiled = None,
        mode = "check",
        workers = 4,
        expect = "success",
        expect_violation_of = "",
        min_distinct_states = 0,
        check_deadlock = False,
        compare_distinct_states = True,
        sim_traces = 1000,
        sim_depth = 100,
        sim_seed = 1,
        jvm_heap = "4g",
        extra_jvm_args = [],
        extra_tlc_args = [],
        tags = [],
        expect_output = [],
        **kwargs):
    """Runs TLC (v1.7.4) or the native EisTLA Rust engine on a spec and checks the outcome.

    The root spec, the config and all `modules` are copied flat into a fresh
    directory under `$TEST_TMPDIR` and the checker runs there, so nothing is ever
    written to the source tree. Full output goes to the test log,
    followed by a one-line verdict (`tlc_test <label>: PASS|FAIL: <reason>`).

    The verdict needs both exit status and output to agree with `expect`:

    | `expect`       | exit status  | checker must print                                   |
    |----------------|--------------|------------------------------------------------------|
    | `"success"`    | 0            | check: `Model checking completed. No error has been  |
    |                |              | found.`; simulate: `Progress: N states checked.` and |
    |                |              | no violation                                         |
    | `"invariant"`  | 12           | `Invariant X is violated.` or `Invariant X is        |
    |                |              | violated by the initial state:`                      |
    | `"property"`   | 13           | `Action property X is violated.`, `Property X is     |
    |                |              | violated by the initial state:` or `Temporal         |
    |                |              | properties were violated.`                           |
    | `"deadlock"`   | 11           | `Deadlock reached.`                                  |
    | `"assumption"` | 10           | `Assumption <location> is false.`                    |
    | `"assert"`     | 14, 75 or 76 | `The first argument of Assert evaluated to FALSE`    |

    Args:
        name: Target name.
        spec: Label of the root module's `.tla` file. The module name is the
            file name without `.tla`.
        config: Label of the TLC `.cfg` file.
        modules: Labels of every other `.tla` file the root module reaches
            through `EXTENDS` or `INSTANCE`, transitively. They may come from
            other packages (which must export them) and may be filegroups.
            Base names must be unique. The standard modules (`Naturals`,
            `Sequences`, `FiniteSets`, `TLC`, ...) ship inside TLC and must
            not be listed.
        compiled: Optional pre-compiled native spec binary label (such as from
            `tla_spec_binary`). When `None` and `--//tla:engine` uses
            `rust`, defaults to `//crates/cli:eistla`.
        mode: `"check"` for exhaustive breadth-first model checking, or
            `"simulate"` for random simulation.
        workers: Number of worker threads, or `"auto"` (equivalently `0`)
            for one per core. A fixed count also tells Bazel how many cores
            the test needs (a `cpu:N` tag), unless `tags` already says.
            Simulation is only reproducible with a fixed count.
        expect: The outcome that makes the test pass. See the table above.
        expect_violation_of: With `expect = "invariant"` or `"property"`: the
            name of the invariant or property that must be the one
            reported as violated.
        min_distinct_states: If positive, fail unless the checker found at least
            this many distinct states. Guards against a spec or config change
            that quietly shrinks the state space until every property holds
            vacuously. Needs `mode = "check"` and `expect = "success"`.
        check_deadlock: Whether a reachable state with no successor is an
            error. Off by default: `-deadlock` is passed, which disables the check.
        compare_distinct_states: Whether to pass `-compare_distinct_states` (or
            suppress state-count comparison in the wrapper when `False`). Defaults
            to `True`.
        sim_traces: Simulation only: number of traces per worker.
        sim_depth: Simulation only: maximum length of each trace.
        sim_seed: Seed for the random number generator. Simulation is driven
            by it; in check mode it only matters to specs that use
            `RandomElement` or the `Randomization` module.
        jvm_heap: Maximum JVM heap (`-Xmx`), such as `"4g"`.
        extra_jvm_args: Additional JVM flags.
        extra_tlc_args: Additional TLC arguments, placed after the generated
            ones.
        tags: Usual meaning.
        expect_output: Extended regular expressions, each of which must match
            a line of checker output, or the test fails even where the outcome
            is the expected one.
        **kwargs: Common test attributes: `size`, `timeout`, `flaky`,
            `visibility`, ...
    """
    for reserved in ("jdk", "tla2tools"):
        if reserved in kwargs:
            fail("tlc_test: %s is an internal attribute and cannot be set" % reserved)

    if workers == "auto" or workers == 0:
        workers = "auto"
    elif type(workers) == "int" and workers > 0:
        if not any([tag.startswith("cpu:") for tag in tags]):
            tags = tags + ["cpu:%d" % workers]
        workers = str(workers)
    else:
        fail("workers must be a positive integer, or 0 or \"auto\" for one worker per core; got %r" % (workers,))

    rust_bin = compiled if compiled != None else _DEFAULT_ENGINE

    _tlc_test(
        name = name,
        spec = spec,
        config = config,
        modules = modules,
        compiled = select({
            _ENGINE_USES_RUST: rust_bin,
            "//conditions:default": None,
        }),
        jdk = select({
            _ENGINE_USES_TLC: _JDK,
            "//conditions:default": None,
        }),
        tla2tools = select({
            _ENGINE_USES_TLC: _TLA2TOOLS,
            "//conditions:default": None,
        }),
        mode = mode,
        workers = workers,
        expect = expect,
        expect_violation_of = expect_violation_of,
        min_distinct_states = min_distinct_states,
        expect_output = expect_output,
        check_deadlock = check_deadlock,
        compare_distinct_states = compare_distinct_states,
        sim_traces = sim_traces,
        sim_depth = sim_depth,
        sim_seed = sim_seed,
        jvm_heap = jvm_heap,
        extra_jvm_args = extra_jvm_args,
        extra_tlc_args = extra_tlc_args,
        tags = tags,
        **kwargs
    )

tla_test = tlc_test
