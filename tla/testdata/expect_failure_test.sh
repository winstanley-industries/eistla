#!/usr/bin/env bash
#
# Passes iff a tlc_test executable fails with the expected verdict.
#
# usage: expect_failure_test.sh <rlocation path of the tlc_test executable> <reason>
#
# The tlc_test must exit with status 1 (a FAIL verdict, as opposed to 2 for a
# harness error) and its last line of output must be
# "tlc_test <label>: FAIL: ..." and contain <reason>.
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

if (( $# != 2 )); then
  echo >&2 "usage: $0 <rlocation path of the tlc_test executable> <reason>"
  exit 2
fi
readonly reason="$2"

tlc_test="$(rlocation "$1" || true)"
if [[ -z "${tlc_test}" || ! -x "${tlc_test}" ]]; then
  echo >&2 "ERROR: tlc_test executable not found in runfiles: $1"
  exit 2
fi

# The tlc_test under test gets a scratch directory of its own.
inner_tmpdir="${TEST_TMPDIR}/tlc_test_under_test"
output="${TEST_TMPDIR}/tlc_test_under_test.log"
mkdir -p "${inner_tmpdir}"

set +e
TEST_TMPDIR="${inner_tmpdir}" "${tlc_test}" >"${output}" 2>&1
status=$?
set -e

sed 's/^/    | /' "${output}"
echo

verdict_line="$(tail -n 1 "${output}")"
if [[ "${status}" != 1 ]]; then
  echo "FAIL: expected the tlc_test to exit with status 1, but it exited with status ${status}"
  exit 1
fi
if [[ "${verdict_line}" != "tlc_test "*": FAIL: "* ]]; then
  echo "FAIL: the last line of output is not a FAIL verdict: ${verdict_line}"
  exit 1
fi
if [[ "${verdict_line}" != *"${reason}"* ]]; then
  echo "FAIL: the tlc_test failed, but not for the expected reason"
  echo "  expected the verdict to contain: ${reason}"
  echo "  actual verdict:                  ${verdict_line}"
  exit 1
fi
echo "PASS: the tlc_test failed as expected: ${verdict_line}"
