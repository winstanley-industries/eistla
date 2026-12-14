"""Implementation of the `tlc_test` rule. Load `tlc_test` from //tla:defs.bzl instead."""

load("@bazel_skylib//lib:shell.bzl", "shell")
load("@bazel_skylib//rules:common_settings.bzl", "BuildSettingInfo")
load("@rules_java//java/common:java_common.bzl", "java_common")

visibility("private")

MODES = ["check", "simulate"]

EXPECTATIONS = ["success", "invariant", "property", "deadlock", "assumption", "assert"]

# Index into TLC's table of fingerprint polynomials (0..130). TLC picks one at
# random unless told otherwise. Fixing it makes every run hash states the same
# way, so that even a fingerprint collision would be reproducible.
_FP_INDEX = 0

_IDENTIFIER_CHARS = "abcdefghijklmnopqrstuvwxyzABCDEFGHIJKLMNOPQRSTUVWXYZ0123456789_"

def _rlocation_path(ctx, runfiles_relative_path):
    """Converts a path relative to the main repository's runfiles dir into an rlocation path."""
    if runfiles_relative_path.startswith("../"):
        return runfiles_relative_path[len("../"):]
    return ctx.workspace_name + "/" + runfiles_relative_path

def _is_identifier(s):
    if not s:
        return False
    for c in s.elems():
        if c not in _IDENTIFIER_CHARS:
            return False
    return True

def _is_jvm_size(s):
    """True for strings such as `512m`, `4g` or `4096M` that `-Xmx` accepts."""
    digits = s[:-1] if s[-1:] in ["k", "K", "m", "M", "g", "G"] else s
    return digits.isdigit() and int(digits) > 0

def _validate(ctx):
    attr = ctx.attr
    if attr.workers != "auto" and not (attr.workers.isdigit() and int(attr.workers) > 0):
        fail("must be a positive integer or \"auto\", got %r" % attr.workers, attr = "workers")
    if not _is_jvm_size(attr.jvm_heap):
        fail("must look like \"512m\" or \"4g\", got %r" % attr.jvm_heap, attr = "jvm_heap")
    if attr.sim_traces <= 0:
        fail("must be positive, got %d" % attr.sim_traces, attr = "sim_traces")
    if attr.sim_depth <= 0:
        fail("must be positive, got %d" % attr.sim_depth, attr = "sim_depth")
    if attr.min_distinct_states < 0:
        fail("must not be negative, got %d" % attr.min_distinct_states, attr = "min_distinct_states")
    if attr.min_distinct_states > 0 and (attr.mode != "check" or attr.expect != "success"):
        fail(
            "needs the state count of a completed exhaustive check, so it requires " +
            "mode = \"check\" and expect = \"success\" (got mode = %r, expect = %r)" % (attr.mode, attr.expect),
            attr = "min_distinct_states",
        )
    if attr.expect_violation_of:
        if attr.expect not in ["invariant", "property"]:
            fail(
                "only applies to expect = \"invariant\" or \"property\", got expect = %r" % attr.expect,
                attr = "expect_violation_of",
            )
        if not _is_identifier(attr.expect_violation_of):
            fail(
                "must be the name of an invariant or property, got %r" % attr.expect_violation_of,
                attr = "expect_violation_of",
            )

    for pattern in attr.expect_output:
        if not pattern:
            fail("must not hold an empty pattern, which every output matches", attr = "expect_output")
        if "\n" in pattern:
            fail(
                "must not hold a pattern with a newline, which grep takes as alternatives, " +
                "any one of which would do, and an empty one matches every output: %r" % pattern,
                attr = "expect_output",
            )

def _flat_tla_files(ctx):
    """Returns the root spec plus all modules, failing if two of them would collide once staged flat."""
    by_basename = {}
    for f in [ctx.file.spec] + ctx.files.modules:
        other = by_basename.get(f.basename)
        if other == None:
            by_basename[f.basename] = f
        elif other.path != f.path:
            fail(
                ("TLC resolves modules by file name from a single directory, so tlc_test stages every .tla " +
                 "file into one flat directory, but two different files are both named %s: %s and %s") %
                (f.basename, other.path, f.path),
            )
    return by_basename.values()

def _tlc_test_impl(ctx):
    _validate(ctx)
    attr = ctx.attr
    tla_files = _flat_tla_files(ctx)
    engine = attr._engine[BuildSettingInfo].value
    uses_tlc = engine in ["tlc", "both"]
    uses_rust = engine in ["rust", "both"]

    jvm_args = [
        "-XX:+UseParallelGC",
        "-Xmx" + attr.jvm_heap,
        # Do not create /tmp/hsperfdata_<user>/<pid> (on macOS, under
        # /var/folders), which is outside $TEST_TMPDIR.
        "-XX:-UsePerfData",
        # Never read ~/.tlaplus/esc.txt, and never report execution statistics to tlapl.us.
        "-Dutil.ExecutionStatisticsCollector.id=NO_STATISTICS",
    ] + attr.extra_jvm_args

    tlc_args = ["-workers", attr.workers, "-cleanup"]
    if not attr.check_deadlock:
        # Counter-intuitively, `-deadlock` turns deadlock checking OFF.
        tlc_args.append("-deadlock")
    if attr.mode == "check":
        # `-lncheck final` checks liveness once, on the complete state graph,
        # rather than again and again while the graph is still growing.
        tlc_args += ["-fp", str(_FP_INDEX), "-seed", str(attr.sim_seed), "-lncheck", "final"]
    else:
        tlc_args += [
            "-simulate",
            "num=%d" % attr.sim_traces,
            "-depth",
            str(attr.sim_depth),
            "-seed",
            str(attr.sim_seed),
        ]
    tlc_args += attr.extra_tlc_args

    runfiles_files = list(tla_files) + [ctx.file.config]
    transitive_files = depset()
    java_path = ""
    jar_path = ""
    if uses_tlc:
        java_runtime = attr.jdk[java_common.JavaRuntimeInfo]
        java_path = _rlocation_path(ctx, java_runtime.java_executable_runfiles_path)
        jar_path = _rlocation_path(ctx, ctx.file.tla2tools.short_path)
        runfiles_files.append(ctx.file.tla2tools)
        transitive_files = java_runtime.files

    rust_bin_path = ""
    if uses_rust:
        rust_bin = ctx.executable.compiled
        rust_bin_path = _rlocation_path(ctx, rust_bin.short_path)
        runfiles_files.append(rust_bin)

    executable = ctx.actions.declare_file(ctx.label.name + ".sh")
    ctx.actions.expand_template(
        template = ctx.file._runner_template,
        output = executable,
        is_executable = True,
        substitutions = {
            # `//pkg:name` rather than the canonical `@@//pkg:name`.
            "%{label}": shell.quote(str(ctx.label).removeprefix("@@")),
            "%{engine}": shell.quote(engine),
            "%{java}": shell.quote(java_path),
            "%{jar}": shell.quote(jar_path),
            "%{rust_bin}": shell.quote(rust_bin_path),
            "%{spec}": shell.quote(_rlocation_path(ctx, ctx.file.spec.short_path)),
            "%{config}": shell.quote(_rlocation_path(ctx, ctx.file.config.short_path)),
            "%{tla_files}": shell.array_literal([_rlocation_path(ctx, f.short_path) for f in tla_files]),
            "%{mode}": shell.quote(attr.mode),
            "%{expect}": shell.quote(attr.expect),
            "%{expect_violation_of}": shell.quote(attr.expect_violation_of),
            "%{min_distinct_states}": shell.quote(str(attr.min_distinct_states)),
            "%{compare_distinct_states}": shell.quote("1" if attr.compare_distinct_states else "0"),
            "%{expect_output}": shell.array_literal(attr.expect_output),
            "%{jvm_args}": shell.array_literal(jvm_args),
            "%{tlc_args}": shell.array_literal(tlc_args),
        },
    )

    runfiles = ctx.runfiles(
        files = runfiles_files,
        transitive_files = transitive_files,
    ).merge(attr._runfiles_lib[DefaultInfo].default_runfiles)
    if uses_rust:
        runfiles = runfiles.merge(attr.compiled[DefaultInfo].default_runfiles)

    return [DefaultInfo(executable = executable, runfiles = runfiles)]

tlc_test = rule(
    implementation = _tlc_test_impl,
    doc = "Runs the TLA+ model checker TLC or native Rust engine on a spec and checks the outcome. See //tla:defs.bzl.",
    test = True,
    attrs = {
        "spec": attr.label(
            doc = "The root module. The file name must be `<ModuleName>.tla`.",
            allow_single_file = [".tla"],
            mandatory = True,
        ),
        "config": attr.label(
            doc = "The TLC configuration file.",
            allow_single_file = [".cfg"],
            mandatory = True,
        ),
        "modules": attr.label_list(
            doc = "Every other .tla file the root module reaches through EXTENDS or INSTANCE, transitively.",
            allow_files = [".tla"],
        ),
        "compiled": attr.label(
            doc = "Pre-compiled Rust checker binary or default engine CLI, selected when engine uses rust.",
            executable = True,
            cfg = "target",
        ),
        # `remotejdk_21` is a rules_java alias that resolves the Java runtime
        # toolchain with --java_runtime_version pinned to the JDK 21 that
        # rules_java downloads. Depending on it, rather than on the toolchain
        # type directly, keeps the test off the host JDK even though Bazel's
        # default for --java_runtime_version is `local_jdk`. Selected by the
        # `tlc_test` macro only when `--//tla:engine` uses `tlc`.
        "jdk": attr.label(
            doc = "Internal; set by the tlc_test macro.",
            providers = [java_common.JavaRuntimeInfo],
        ),
        "tla2tools": attr.label(
            doc = "Internal; set by the tlc_test macro.",
            allow_single_file = [".jar"],
        ),
        "mode": attr.string(default = "check", values = MODES),
        "workers": attr.string(default = "4"),
        "expect": attr.string(default = "success", values = EXPECTATIONS),
        "expect_violation_of": attr.string(),
        "min_distinct_states": attr.int(default = 0),
        "expect_output": attr.string_list(),
        "check_deadlock": attr.bool(default = False),
        "compare_distinct_states": attr.bool(default = True),
        "sim_traces": attr.int(default = 1000),
        "sim_depth": attr.int(default = 100),
        "sim_seed": attr.int(default = 1),
        "jvm_heap": attr.string(default = "4g"),
        "extra_jvm_args": attr.string_list(),
        "extra_tlc_args": attr.string_list(),
        "_engine": attr.label(
            default = Label("//tla:engine"),
            providers = [BuildSettingInfo],
        ),
        "_runfiles_lib": attr.label(default = Label("@rules_shell//shell/runfiles")),
        "_runner_template": attr.label(
            default = Label("//tla:private/tlc_runner.sh.tpl"),
            allow_single_file = True,
        ),
    },
)
