"""Bazel test macros for external public TLA+ acceptance suites (`//tests/acceptance`)."""

load("@bazel_skylib//lib:shell.bzl", "shell")
load("@rules_shell//shell:sh_test.bzl", "sh_test")
load("//tla:defs.bzl", "tla_spec_binary", "tlc_test")

_DEFAULT_ENGINE = Label("//crates/cli:eistla")
_ENGINE_TLC = Label("//tla:engine_tlc")
_ENGINE_BOTH = Label("//tla:engine_both")
_ENGINE_USES_RUST = Label("//tla:engine_uses_rust")
_ENGINE_USES_TLC = Label("//tla:engine_uses_tlc")
_JDK = Label("@rules_java//toolchains:remotejdk_21")
_TLA2TOOLS = Label("@tla2tools//file")
_CLI_RUNNER = Label("//tests/acceptance:acceptance_cli_runner.sh")
_CLUSTER_RUNNER = Label("//tests/acceptance:acceptance_cluster_runner.sh")
_RUNFILES_DEP = Label("@rules_shell//shell/runfiles")

_EXPECT_TO_EXIT_CODE = {
    "success": 0,
    "assumption": 10,
    "deadlock": 11,
    "invariant": 12,
    "property": 13,
}

def _bazel_arg_escape(value):
    """Escapes `$` for Bazel Make-variable expansion, then shell-quotes for `sh_test.args`."""
    return shell.quote(value.replace("$", "$$"))

def _validate_patterns(patterns, attr_name):
    for pattern in patterns:
        if not pattern:
            fail("%s must not contain an empty pattern" % attr_name)
        if "\n" in pattern:
            fail("%s must not contain newlines: %r" % (attr_name, pattern))

def acceptance_cluster_test(
        name,
        spec,
        config,
        modules = [],
        compiled = None,
        nodes = 3,
        workers_per_node = 1,
        batch_size = 256,
        check_deadlock = False,
        tlc_compatible = True,
        cli_args = [],
        expect_exit_code = 0,
        min_distinct_states = 0,
        expect_output = [],
        size = "medium",
        tags = [],
        **kwargs):
    """Runs an N-node distributed loopback cluster acceptance test and optionally cross-checks TLC.

    Args:
        name: Test target name.
        spec: Root `.tla` specification label.
        config: `.cfg` configuration file label.
        modules: Transitive `.tla` module labels.
        compiled: Optional pre-compiled `tla_spec_binary` label (defaults to `//crates/cli:eistla`).
        nodes: Number of cluster nodes to spawn on loopback TCP.
        workers_per_node: Worker threads per node (`-workers`).
        batch_size: State batch size passed via `--cluster-batch-size`.
        check_deadlock: When False, passes `-deadlock` to disable deadlock checking.
        tlc_compatible: Whether `@tla2tools` v1.7.4 supports cross-checking this spec.
        cli_args: Extra CLI arguments passed to every cluster node (and TLC when compatible).
        expect_exit_code: Expected exit code for all cluster nodes (and TLC when compatible).
        min_distinct_states: Minimum distinct states required on success.
        expect_output: Extended regular expressions that must match node 0 output (and TLC when compatible).
        size: Bazel test size.
        tags: Bazel test tags (`cpu:<nodes * workers_per_node>` added automatically if absent).
        **kwargs: Additional attributes forwarded to `sh_test`.
    """
    if nodes < 1:
        fail("acceptance_cluster_test(%s): nodes must be >= 1, got %d" % (name, nodes))
    if workers_per_node < 1:
        fail("acceptance_cluster_test(%s): workers_per_node must be >= 1, got %d" % (name, workers_per_node))
    if batch_size < 1:
        fail("acceptance_cluster_test(%s): batch_size must be >= 1, got %d" % (name, batch_size))
    if min_distinct_states < 0:
        fail("acceptance_cluster_test(%s): min_distinct_states must be >= 0, got %d" % (name, min_distinct_states))
    _validate_patterns(expect_output, "expect_output")

    tags = list(tags)
    if "acceptance" not in tags:
        tags.append("acceptance")
    if not any([tag.startswith("cpu:") for tag in tags]):
        tags.append("cpu:%d" % (nodes * workers_per_node))

    rust_bin = compiled if compiled != None else _DEFAULT_ENGINE
    check_deadlock_str = "1" if check_deadlock else "0"
    tlc_compat_str = "1" if tlc_compatible else "0"

    common_args = [
        "--label=" + native.package_name() + ":" + name,
        "--nodes=%d" % nodes,
        "--workers-per-node=%d" % workers_per_node,
        "--batch-size=%d" % batch_size,
        "--check-deadlock=" + check_deadlock_str,
        "--tlc-compatible=" + tlc_compat_str,
        "--expect-exit-code=%d" % expect_exit_code,
        "--min-distinct-states=%d" % min_distinct_states,
        "--spec=$(rlocationpath %s)" % spec,
        "--config=$(rlocationpath %s)" % config,
    ]
    for mod in modules:
        common_args.append("--module=$(rlocationpath %s)" % mod)
    for arg in cli_args:
        common_args.append(_bazel_arg_escape("--cli-arg=" + arg))
    for pat in expect_output:
        common_args.append(_bazel_arg_escape("--expect-output=" + pat))

    engine_arg = select({
        _ENGINE_TLC: ["--engine=tlc"],
        _ENGINE_BOTH: ["--engine=both"],
        "//conditions:default": ["--engine=rust"],
    })

    spec_inputs = [spec, config] + modules

    if not tlc_compatible:
        args = engine_arg + select({
            _ENGINE_TLC: ["--skip-reason=not-supported-in-tlc-v1.7.4"],
            "//conditions:default": common_args + ["--rust-bin=$(rlocationpath %s)" % rust_bin],
        })
        data = select({
            _ENGINE_TLC: [],
            "//conditions:default": [rust_bin] + spec_inputs,
        })
        toolchains = []
    else:
        args = (
            engine_arg +
            common_args +
            select({
                _ENGINE_USES_RUST: ["--rust-bin=$(rlocationpath %s)" % rust_bin],
                "//conditions:default": [],
            }) +
            select({
                _ENGINE_USES_TLC: [
                    "--java=$(JAVA_ROOTPATH)",
                    "--jar=$(rlocationpath %s)" % _TLA2TOOLS,
                ],
                "//conditions:default": [],
            })
        )
        data = (
            spec_inputs +
            select({
                _ENGINE_USES_RUST: [rust_bin],
                "//conditions:default": [],
            }) +
            select({
                _ENGINE_USES_TLC: [_JDK, _TLA2TOOLS],
                "//conditions:default": [],
            })
        )
        toolchains = [_JDK]

    sh_test(
        name = name,
        srcs = [_CLUSTER_RUNNER],
        args = args,
        data = data,
        deps = [_RUNFILES_DEP],
        toolchains = toolchains,
        size = size,
        tags = tags,
        **kwargs
    )

def acceptance_tlc_test(
        name,
        spec,
        config,
        modules = [],
        with_aot = False,
        with_cluster = False,
        cluster_nodes = 3,
        cluster_size = "medium",
        extern_modules = [],
        compiled = None,
        expect = "success",
        check_deadlock = False,
        min_distinct_states = 0,
        expect_output = [],
        tags = [],
        **kwargs):
    """Runs an external acceptance spec via `tlc_test`, optionally also with AOT and Cluster.

    Args:
        name: Base test target name.
        spec: Root `.tla` specification label.
        config: `.cfg` configuration file label.
        modules: Transitive `.tla` module labels.
        with_aot: When True, also builds `<name>_aot_bin` via `tla_spec_binary` and emits `<name>_aot`.
        with_cluster: When True, also emits `<name>_cluster` via `acceptance_cluster_test`.
        cluster_nodes: Number of cluster nodes when `with_cluster = True`.
        cluster_size: Bazel test size for `<name>_cluster`.
        extern_modules: Extern module names passed to `tla_spec_binary` when `with_aot = True`.
        compiled: Optional pre-compiled `tla_spec_binary` label (incompatible with `with_aot = True`).
        expect: Expected `tlc_test` outcome (`success`, `invariant`, `property`, `deadlock`, `assumption`, `assert`).
        check_deadlock: Whether deadlock checking is enabled.
        min_distinct_states: Minimum distinct states required when `expect = "success"`.
        expect_output: Extended regular expressions that must match checker output.
        tags: Bazel test tags.
        **kwargs: Additional attributes forwarded to `tlc_test`.
    """
    if with_aot and compiled != None:
        fail("acceptance_tlc_test(%s): cannot specify both with_aot = True and compiled" % name)

    tags = list(tags)
    if "acceptance" not in tags:
        tags.append("acceptance")

    tlc_test(
        name = name,
        spec = spec,
        config = config,
        modules = modules,
        compiled = compiled,
        expect = expect,
        check_deadlock = check_deadlock,
        min_distinct_states = min_distinct_states,
        expect_output = expect_output,
        tags = tags,
        **kwargs
    )

    if with_aot:
        aot_bin_name = name + "_aot_bin"
        tla_spec_binary(
            name = aot_bin_name,
            spec = spec,
            modules = modules,
            extern_modules = extern_modules,
            testonly = True,
            visibility = kwargs.get("visibility"),
        )
        tlc_test(
            name = name + "_aot",
            spec = spec,
            config = config,
            modules = modules,
            compiled = ":" + aot_bin_name,
            expect = expect,
            check_deadlock = check_deadlock,
            min_distinct_states = min_distinct_states,
            expect_output = expect_output,
            tags = tags,
            **kwargs
        )

    if with_cluster:
        if expect not in _EXPECT_TO_EXIT_CODE:
            fail("acceptance_tlc_test(%s): with_cluster=True unsupported for expect=%r" % (name, expect))
        cluster_ec = _EXPECT_TO_EXIT_CODE[expect]
        cluster_min_states = min_distinct_states if expect == "success" else 0
        acceptance_cluster_test(
            name = name + "_cluster",
            spec = spec,
            config = config,
            modules = modules,
            nodes = cluster_nodes,
            check_deadlock = check_deadlock,
            tlc_compatible = True,
            expect_exit_code = cluster_ec,
            min_distinct_states = cluster_min_states,
            expect_output = expect_output,
            size = cluster_size,
            tags = tags,
        )

def acceptance_cli_test(
        name,
        spec,
        config = None,
        modules = [],
        data_files = {},
        env_vars = {},
        needs_java = False,
        compiled = None,
        tlc_compatible = False,
        cli_args = [],
        extra_eistla_args = [],
        extra_tlc_args = [],
        expect_exit_codes = [0],
        tlc_expect_exit_codes = [],
        expect_output = [],
        forbid_output = [],
        expect_files = [],
        check_distinct_states_match = False,
        size = "small",
        tags = [],
        **kwargs):
    """Runs CLI-level acceptance tests without `tlc_runner.sh.tpl` flag stripping or exit-code limits.

    Args:
        name: Test target name.
        spec: Root `.tla` specification label.
        config: Optional `.cfg` configuration file label.
        modules: Transitive `.tla` module labels.
        data_files: Mapping of relative workdir path to non-TLA data file label (e.g. `.ndjson`/`.json`).
        env_vars: Mapping of environment variable names to values set for checker execution.
        needs_java: Whether to provide Bazel's `remotejdk_21` `java` on `PATH` during Rust execution.
        compiled: Optional pre-compiled `tla_spec_binary` label.
        tlc_compatible: Whether `@tla2tools` v1.7.4 supports this test.
        cli_args: Arguments passed verbatim to both EisTLA and TLC (when compatible).
        extra_eistla_args: Additional arguments passed only to EisTLA.
        extra_tlc_args: Additional arguments passed only to TLC.
        expect_exit_codes: Allowed exit codes for EisTLA (and TLC unless `tlc_expect_exit_codes` is set).
        tlc_expect_exit_codes: Optional exit code override list for TLC when it differs from EisTLA.
        expect_output: Extended regular expressions that must match checker output.
        forbid_output: Extended regular expressions that must not match checker output.
        expect_files: Relative paths that must exist in the working directory after execution.
        check_distinct_states_match: When True and running both engines, assert equal distinct state counts.
        size: Bazel test size.
        tags: Bazel test tags.
        **kwargs: Additional attributes forwarded to `sh_test`.
    """
    if not expect_exit_codes:
        fail("acceptance_cli_test(%s): expect_exit_codes must not be empty" % name)
    _validate_patterns(expect_output, "expect_output")
    _validate_patterns(forbid_output, "forbid_output")

    tags = list(tags)
    if "acceptance" not in tags:
        tags.append("acceptance")

    rust_bin = compiled if compiled != None else _DEFAULT_ENGINE
    is_compiled_str = "1" if compiled != None else "0"
    tlc_compat_str = "1" if tlc_compatible else "0"
    distinct_match_str = "1" if check_distinct_states_match else "0"

    common_args = [
        "--label=" + native.package_name() + ":" + name,
        "--is-compiled=" + is_compiled_str,
        "--tlc-compatible=" + tlc_compat_str,
        "--check-distinct-states-match=" + distinct_match_str,
        "--spec=$(rlocationpath %s)" % spec,
    ]
    if config != None:
        common_args.append("--config=$(rlocationpath %s)" % config)
    for mod in modules:
        common_args.append("--module=$(rlocationpath %s)" % mod)
    for rel_path, label in data_files.items():
        common_args.append(_bazel_arg_escape("--data-rel=" + rel_path + "=") + "$(rlocationpath %s)" % label)
    for k, v in env_vars.items():
        common_args.append(_bazel_arg_escape("--env=" + k + "=" + v))
    for arg in cli_args:
        common_args.append(_bazel_arg_escape("--cli-arg=" + arg))
    for arg in extra_eistla_args:
        common_args.append(_bazel_arg_escape("--eistla-arg=" + arg))
    for arg in extra_tlc_args:
        common_args.append(_bazel_arg_escape("--tlc-arg=" + arg))
    for code in expect_exit_codes:
        common_args.append("--expect-exit-code=%d" % code)
    for code in tlc_expect_exit_codes:
        common_args.append("--tlc-expect-exit-code=%d" % code)
    for pat in expect_output:
        common_args.append(_bazel_arg_escape("--expect-output=" + pat))
    for pat in forbid_output:
        common_args.append(_bazel_arg_escape("--forbid-output=" + pat))
    for f in expect_files:
        common_args.append(_bazel_arg_escape("--expect-file=" + f))

    engine_arg = select({
        _ENGINE_TLC: ["--engine=tlc"],
        _ENGINE_BOTH: ["--engine=both"],
        "//conditions:default": ["--engine=rust"],
    })

    raw_spec_inputs = [spec] + modules + ([config] if config != None else []) + list(data_files.values())
    spec_inputs = []
    for item in raw_spec_inputs:
        if item not in spec_inputs:
            spec_inputs.append(item)

    if not tlc_compatible:
        args = engine_arg + select({
            _ENGINE_TLC: ["--skip-reason=not-supported-in-tlc-v1.7.4"],
            "//conditions:default": common_args + ["--rust-bin=$(rlocationpath %s)" % rust_bin] + (["--java=$(JAVA_ROOTPATH)"] if needs_java else []),
        })
        data = select({
            _ENGINE_TLC: [],
            "//conditions:default": [rust_bin] + spec_inputs + ([_JDK] if needs_java else []),
        })
        toolchains = [_JDK] if needs_java else []
    else:
        args = (
            engine_arg +
            common_args +
            select({
                _ENGINE_USES_RUST: ["--rust-bin=$(rlocationpath %s)" % rust_bin],
                "//conditions:default": [],
            }) +
            select({
                _ENGINE_USES_TLC: [
                    "--java=$(JAVA_ROOTPATH)",
                    "--jar=$(rlocationpath %s)" % _TLA2TOOLS,
                ],
                "//conditions:default": [],
            })
        )
        data = (
            spec_inputs +
            select({
                _ENGINE_USES_RUST: [rust_bin],
                "//conditions:default": [],
            }) +
            select({
                _ENGINE_USES_TLC: [_JDK, _TLA2TOOLS],
                "//conditions:default": [],
            })
        )
        toolchains = [_JDK]

    sh_test(
        name = name,
        srcs = [_CLI_RUNNER],
        args = args,
        data = data,
        deps = [_RUNFILES_DEP],
        toolchains = toolchains,
        size = size,
        tags = tags,
        **kwargs
    )
