"""Helpers for testing that `tlc_test` fails when it should."""

load("@bazel_skylib//lib:shell.bzl", "shell")
load("@bazel_skylib//lib:unittest.bzl", "analysistest", "asserts")
load("@rules_shell//shell:sh_test.bzl", "sh_test")
load("//tla:defs.bzl", "tlc_test")

visibility("private")

def failing_tlc_test(name, reason, **kwargs):
    """Declares a `tlc_test` that must fail when run, and a test that checks that it does.

    Creates two targets:

    * `<name>`: the `tlc_test` itself, tagged `manual` so that wildcards skip
      it. `bazel test` it directly to watch it fail.
    * `<name>_fails`: passes iff `<name>` fails with a verdict line containing
      `reason`.

    Args:
        name: Name of the failing `tlc_test`.
        reason: Text that the `tlc_test <label>: FAIL: ...` line must contain.
        **kwargs: Passed on to `tlc_test`.
    """
    tlc_test(
        name = name,
        size = kwargs.pop("size", "small"),
        tags = kwargs.pop("tags", []) + ["manual"],
        **kwargs
    )
    sh_test(
        name = name + "_fails",
        size = "small",
        srcs = ["expect_failure_test.sh"],
        args = [
            "$(rlocationpath :%s)" % name,
            shell.quote(reason),
        ],
        data = [":" + name],
        deps = ["@rules_shell//shell/runfiles"],
    )

def _analysis_failure_test_impl(ctx):
    env = analysistest.begin(ctx)
    asserts.expect_failure(env, ctx.attr.message)
    return analysistest.end(env)

_analysis_failure_test = analysistest.make(
    _analysis_failure_test_impl,
    attrs = {"message": attr.string(mandatory = True)},
    expect_failure = True,
)

def rejected_tlc_test(name, message, **kwargs):
    """Declares a `tlc_test` that Bazel must refuse to analyze, and a test that checks that it does.

    Creates two targets:

    * `<name>`: the invalid `tlc_test`, tagged `manual` so that wildcards skip
      it. `bazel build` it directly to see the error.
    * `<name>_is_rejected`: passes iff analyzing `<name>` fails with an error
      containing `message`.

    Args:
        name: Name of the invalid `tlc_test`.
        message: Text that the analysis error must contain.
        **kwargs: Passed on to `tlc_test`.
    """
    tlc_test(
        name = name,
        tags = kwargs.pop("tags", []) + ["manual"],
        **kwargs
    )
    _analysis_failure_test(
        name = name + "_is_rejected",
        size = "small",
        message = message,
        target_under_test = ":" + name,
    )
