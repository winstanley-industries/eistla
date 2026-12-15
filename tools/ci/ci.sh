#!/usr/bin/env bash
#
# `bazel ci` and `bazel format`, which tools/bazel hands to this script.
#
# Must stay compatible with bash 3.2, the /bin/bash that ships with macOS.

set -euo pipefail

usage() {
  cat <<'EOF'
usage: bazel ci [--base=<rev> | --targets=<file> | --shard=<index>/<total>] [--no-lint] [<bazel flag>...]
       bazel ci [--base=<rev> | --shard=<index>/<total>] --print-targets
       bazel format

bazel ci runs every check that CI runs, with the same pinned tools and flags:

  1. lint: buildifier, shellcheck, ruff, actionlint, zizmor (//tools/ci:lint)
  2. build every target, with pedantic clippy and rustfmt on the Rust ones
  3. test every test, except the `manual` ones (the deep TLC models)

Every step runs even if an earlier one fails, and the exit status is non-zero
if any did. The build and the tests use `--config=ci` from .bazelrc; any
<bazel flag> is added to them.

  --base=<rev>   Build and test only the targets that differ between the
                 merge base of <rev> and HEAD, and the working tree, as
                 bazel-contrib/target-determinator works them out. A pull
                 request runs this, with its base branch as <rev>. Lint
                 always covers every file.

  --targets=<file>
                 Build and test the targets listed in <file>, one per line,
                 instead of working them out. A relative path is from the
                 workspace root.

  --shard=<index>/<total>
                 Deterministically partition all non-manual targets into
                 <total> shards (0 <= <index> < <total>), grouping each spec's
                 AOT binary with its tests so binaries are built on one shard.

  --no-lint      Skip step 1.

  --print-targets
                 Only print the targets that steps 2 and 3 would build and
                 test, one per line, and exit; everything else goes to
                 stderr.

bazel format rewrites, in place, what a formatter can fix: Starlark
(buildifier), Python (ruff) and Rust (rustfmt).
EOF
}

# Startup options come before the command; keep them for every Bazel run.
STARTUP=()
while [ $# -gt 0 ]; do
  case "$1" in
    -*) STARTUP+=("$1"); shift ;;
    *) break ;;
  esac
done
COMMAND=$1
shift

# Bash 3.2 treats "${a[@]}" of an empty array as unset under `set -u`.
bazel() {
  "$BAZEL_REAL" ${STARTUP[@]+"${STARTUP[@]}"} "$@"
}

# The workspace, wherever in it this was started.
cd "$(dirname "${BASH_SOURCE[0]}")/../.."

section() {
  echo
  echo "======== $* ========"
}

###############################################################################
# bazel format
###############################################################################

if [ "$COMMAND" = format ]; then
  if [ $# -gt 0 ]; then
    usage >&2
    exit 2
  fi
  section "Starlark and Python"
  bazel run //tools/ci:format
  section "Rust"
  bazel run @rules_rust//:rustfmt
  exit 0
fi

###############################################################################
# bazel ci
###############################################################################

BASE=
LINT=1
PRINT=
TARGETS_FROM=
SHARD=
EXTRA_FLAGS=()
while [ $# -gt 0 ]; do
  case "$1" in
    -h | --help) usage; exit 0 ;;
    --base=*) BASE=${1#--base=}; shift ;;
    --base) BASE=${2:?--base needs a revision}; shift 2 ;;
    --targets=*) TARGETS_FROM=${1#--targets=}; shift ;;
    --shard=*) SHARD=${1#--shard=}; shift ;;
    --shard) SHARD=${2:?--shard needs <index>/<total>}; shift 2 ;;
    --no-lint) LINT=; shift ;;
    --print-targets) PRINT=1; LINT=; shift ;;
    *) EXTRA_FLAGS+=("$1"); shift ;;
  esac
done

if [ -n "$BASE" ] && [ -n "$TARGETS_FROM" ]; then
  echo >&2 "bazel ci: --base and --targets cannot be used together"
  exit 2
fi
if [ -n "$SHARD" ] && { [ -n "$BASE" ] || [ -n "$TARGETS_FROM" ]; }; then
  echo >&2 "bazel ci: --shard cannot be used with --base or --targets"
  exit 2
fi

SHARD_INDEX=
SHARD_TOTAL=
if [ -n "$SHARD" ]; then
  case "$SHARD" in
    */*)
      SHARD_INDEX=${SHARD%%/*}
      SHARD_TOTAL=${SHARD#*/}
      ;;
    *)
      echo >&2 "bazel ci: --shard must be <index>/<total>, got '$SHARD'"
      exit 2
      ;;
  esac
  case "$SHARD_INDEX:$SHARD_TOTAL" in
    *[!0-9:]* | :* | *:)
      echo >&2 "bazel ci: --shard must use non-negative integers, got '$SHARD'"
      exit 2
      ;;
  esac
  if [ "$SHARD_TOTAL" -lt 1 ] || [ "$SHARD_INDEX" -ge "$SHARD_TOTAL" ]; then
    echo >&2 "bazel ci: --shard requires 0 <= index < total and total >= 1, got '$SHARD'"
    exit 2
  fi
fi

# With --print-targets, the targets are the only output; the rest goes to
# stderr.
if [ -n "$PRINT" ]; then
  exec 3>&1 1>&2
fi

FLAGS=(--config=ci ${EXTRA_FLAGS[@]+"${EXTRA_FLAGS[@]}"})
FAILED=()

if [ -n "$LINT" ]; then
  section "lint"
  if ! bazel run "${FLAGS[@]}" //tools/ci:lint; then
    FAILED+=(lint)
  fi
fi

# Bazel's wildcards skip `manual` targets, but a target named on the command
# line runs even if it is manual; target-determinator names targets.
TARGETS_FILE=$(mktemp "${TMPDIR:-/tmp}/bazel-ci-targets.XXXXXX")
trap 'rm -f "$TARGETS_FILE"' EXIT

if [ -n "$TARGETS_FROM" ]; then
  cp "$TARGETS_FROM" "$TARGETS_FILE"
elif [ -n "$SHARD" ]; then
  section "targets for shard $SHARD_INDEX/$SHARD_TOTAL"
  # shellcheck disable=SC2016 # $t is a query variable and $0 is an awk field
  bazel query --noshow_progress 'let t = //... in $t - attr(tags, "\bmanual\b", $t)' \
    | LC_ALL=C sort \
    | awk -v shard="$SHARD_INDEX" -v total="$SHARD_TOTAL" '
        {
          key = $0
          sub(/(_cluster_aot|_aot_bin_gen|_aot_bin|_aot|_cluster|_hir|_codegen|_pass)$/, "", key)
          if (!(key in grp)) {
            grp[key] = next_grp++
          }
          if ((grp[key] % total) == shard) {
            print $0
          }
        }
      ' >"$TARGETS_FILE"
  echo "$(wc -l <"$TARGETS_FILE" | tr -d ' ') targets in shard $SHARD_INDEX/$SHARD_TOTAL"
elif [ -z "$BASE" ]; then
  echo "//..." >"$TARGETS_FILE"
else
  section "targets that differ from $BASE"
  MERGE_BASE=$(git merge-base "$BASE" HEAD)
  echo "merge base: $(git log -1 --format='%h %s' "$MERGE_BASE")"
  TD_STARTUP=()
  for opt in ${STARTUP[@]+"${STARTUP[@]}"}; do
    TD_STARTUP+=(--bazel-startup-opts="$opt")
  done
  # --targets leaves `manual` targets out of the answer. --build_tag_filters
  # leaves them out of what cquery analyzes: //tla/testdata has manual
  # targets that fail analysis on purpose, and pass only under the tests that
  # check that they do.
  # shellcheck disable=SC2016 # $t is a query variable, not a shell one
  if ! bazel run --noshow_progress --ui_event_filters=-info \
    @ci_tools//:target-determinator -- \
    --bazel="$BAZEL_REAL" \
    ${TD_STARTUP[@]+"${TD_STARTUP[@]}"} \
    --bazel-opts=--build_tag_filters=-manual \
    --working-directory="$PWD" \
    --targets='let t = //... in $t - attr(tags, "\bmanual\b", $t)' \
    "$MERGE_BASE" >"$TARGETS_FILE"; then
    echo >&2 "target-determinator failed"
    exit 1
  fi
  echo "$(wc -l <"$TARGETS_FILE" | tr -d ' ') targets differ:"
  sed 's/^/  /' "$TARGETS_FILE"
fi

if [ -n "$PRINT" ]; then
  cat "$TARGETS_FILE" >&3
  exit 0
fi

if [ -s "$TARGETS_FILE" ]; then
  section "build and test"
  # Exit status 4: everything built, and no test was left to run, either
  # because none of the targets is a test or because the flags filtered them out.
  status=0
  bazel test "${FLAGS[@]}" --skip_incompatible_explicit_targets --target_pattern_file="$TARGETS_FILE" || status=$?
  if [ "$status" -ne 0 ] && [ "$status" -ne 4 ]; then
    FAILED+=("build and test")
  fi
else
  echo "Nothing to build or test."
fi

section "result"
if [ ${#FAILED[@]} -gt 0 ]; then
  echo "FAILED: ${FAILED[*]}"
  exit 1
fi
echo "PASSED"
