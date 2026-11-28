#!/usr/bin/env bash
#
# Lints, or formats, every file in the repository that no Bazel rule covers:
#
#   Starlark (BUILD, .bzl, MODULE.bazel)   buildifier: format and lint
#   shell scripts                          shellcheck
#   Python                                 ruff: format and lint
#   GitHub Actions workflows               actionlint, and zizmor for security
#
# usage: bazel run //tools/ci:lint      (lint.sh check) report; exit 1 on any problem
#        bazel run //tools/ci:format    (lint.sh fix)   rewrite files where a tool can
#
# Runs on the files git knows of, tracked or untracked but not ignored, in the
# workspace that `bazel run` was started in. Each tool is a prebuilt binary
# from @ci_tools, passed in by rlocation path in the environment.
#
# Must stay compatible with bash 3.2, the /bin/bash that ships with macOS.

# --- begin runfiles.bash initialization v4 ---
# Copy-pasted from the Bazel Bash runfiles library v4.
set -uo pipefail; set +e; f=bazel_tools/tools/bash/runfiles/runfiles.bash; _rf_p=; _rf_a=
if [ -n "${AWK:-}" ] || [ "${RULES_SHELL_RUNFILES_USE_AWK:-}" != 0 ]; then _rf_a=1; fi
_rf_d() { [ -f "$1/$f" ] && _rf_p="$1/$f"; }
# shellcheck disable=SC2016 # the awk program is meant to be single-quoted
_rf_m() { [ -f "$1" ] || return 1; if [ -n "$_rf_a" ]; then \
  _rf_p=$(${AWK:-awk} -v k="$f " 'index($0,k)==1{print substr($0,length(k)+1);m=1;exit}END{exit !m}' < "$1" 2>/dev/null); case $? in 0) return;; 1) return 1;; esac; fi; \
  while IFS= read -r _rf_l || [ -n "$_rf_l" ]; do \
  case "$_rf_l" in "$f "*) _rf_p="${_rf_l#"$f "}"; return;; esac; done < "$1"; return 1; }
_rf_d "${RUNFILES_DIR:-/dev/null}" || _rf_m "${RUNFILES_MANIFEST_FILE:-/dev/null}" || \
  _rf_d "$0.runfiles" || _rf_m "$0.runfiles_manifest" || _rf_m "$0.exe.runfiles_manifest" || \
  { echo>&2 "ERROR: cannot find $f"; exit 1; }
# shellcheck disable=SC1090
. "$_rf_p" || { echo>&2 "ERROR: cannot source $_rf_p"; exit 1; }; f=; unset -f _rf_d _rf_m; unset _rf_l _rf_p _rf_a; set -e
# --- end runfiles.bash initialization v4 ---

set -euo pipefail

MODE=${1:?usage: lint.sh check|fix}
case "$MODE" in
  check | fix) ;;
  *) echo >&2 "usage: lint.sh check|fix"; exit 2 ;;
esac

tool() {
  local path
  path=$(rlocation "$1") || true
  if [ -z "$path" ] || [ ! -x "$path" ]; then
    echo >&2 "lint.sh: cannot find $1 in the runfiles"
    exit 2
  fi
  echo "$path"
}

ACTIONLINT=$(tool "$ACTIONLINT")
BUILDIFIER=$(tool "$BUILDIFIER")
RUFF=$(tool "$RUFF")
SHELLCHECK=$(tool "$SHELLCHECK")
ZIZMOR=$(tool "$ZIZMOR")

cd "${BUILD_WORKSPACE_DIRECTORY:?run this with bazel run}"

###############################################################################
# Which files to look at.
###############################################################################

STARLARK=()
SHELL_SCRIPTS=()
PYTHON=()
WORKFLOWS=()

is_shell_script() {
  local first_line
  IFS= read -r first_line <"$1" || true
  case "$first_line" in
    '#!/bin/sh'* | '#!/bin/bash'* | '#!/usr/bin/env bash'* | '#!/usr/bin/env sh'*) return 0 ;;
  esac
  return 1
}

while IFS= read -r -d '' file; do
  # Tracked, but deleted in the working tree.
  [ -f "$file" ] || continue
  case "$file" in
    BUILD | */BUILD | *.bazel | *.bzl) STARLARK+=("$file") ;;
    *.py) PYTHON+=("$file") ;;
    .github/workflows/*.yml | .github/workflows/*.yaml) WORKFLOWS+=("$file") ;;
    *.sh | *.bash) SHELL_SCRIPTS+=("$file") ;;
    *.*) ;;
    *) if is_shell_script "$file"; then SHELL_SCRIPTS+=("$file"); fi ;;
  esac
done < <(git ls-files -z --cached --others --exclude-standard)

###############################################################################
# Run the tools. Every check runs even after one fails, so that one run reports
# every problem.
###############################################################################

FAILED=()

# run <name> <command...>: runs a check, and records its name if it fails.
run() {
  local name=$1
  shift
  echo "--- $name"
  if ! "$@"; then
    FAILED+=("$name")
  fi
}

# Bash 3.2 treats "${a[@]}" of an empty array as unset under `set -u`.
if [ ${#STARLARK[@]} -gt 0 ]; then
  if [ "$MODE" = check ]; then
    run "buildifier" "$BUILDIFIER" -mode=check -lint=warn "${STARLARK[@]}"
  else
    run "buildifier" "$BUILDIFIER" -mode=fix -lint=fix "${STARLARK[@]}"
  fi
fi

if [ ${#PYTHON[@]} -gt 0 ]; then
  if [ "$MODE" = check ]; then
    run "ruff format" "$RUFF" format --no-cache --check --diff "${PYTHON[@]}"
    run "ruff check" "$RUFF" check --no-cache "${PYTHON[@]}"
  else
    run "ruff format" "$RUFF" format --no-cache "${PYTHON[@]}"
    run "ruff check" "$RUFF" check --no-cache --fix "${PYTHON[@]}"
  fi
fi

# The rest only report; they have nothing to fix with.
if [ "$MODE" = check ]; then
  if [ ${#SHELL_SCRIPTS[@]} -gt 0 ]; then
    run "shellcheck" "$SHELLCHECK" --external-sources "${SHELL_SCRIPTS[@]}"
  fi
  if [ ${#WORKFLOWS[@]} -gt 0 ]; then
    # actionlint also shellchecks each `run:` step, with the same shellcheck.
    run "actionlint" "$ACTIONLINT" -shellcheck="$SHELLCHECK" "${WORKFLOWS[@]}"
    # Offline: the audits that query the GitHub API would make the result
    # depend on the network and on a token.
    run "zizmor" "$ZIZMOR" --offline --no-progress --persona=regular .github
  fi
fi

if [ ${#FAILED[@]} -gt 0 ]; then
  echo >&2
  echo >&2 "FAILED: ${FAILED[*]}"
  if [ "$MODE" = check ]; then
    echo >&2 "'bazel format' fixes formatting; the rest has to be fixed by hand."
  fi
  exit 1
fi
echo "--- all clean"
