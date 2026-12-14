#!/usr/bin/env bash
#
# Verifies ENGINE=both comparison guards in //tla:private/tlc_runner.sh.tpl
# directly using mock rust_bin and java stubs (bash 3.2 & shellcheck clean).

# --- begin runfiles.bash initialization v4 ---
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

tpl_path="$(rlocation "${TEST_WORKSPACE}/tla/private/tlc_runner.sh.tpl" || true)"
if [[ -z "${tpl_path}" || ! -f "${tpl_path}" ]]; then
  echo >&2 "ERROR: tlc_runner.sh.tpl not found in runfiles"
  exit 2
fi

mock_rf="${TEST_TMPDIR}/mock_runfiles/${TEST_WORKSPACE}/mock"
mkdir -p "${mock_rf}" "${TEST_TMPDIR}/inner_tmp"
ln -s "$(dirname "$(rlocation bazel_tools/tools/bash/runfiles/runfiles.bash)")" \
  "${TEST_TMPDIR}/mock_runfiles/bazel_tools_placeholder" >/dev/null 2>&1 || true

# Copy the real runfiles tree into mock_runfiles so runfiles.bash resolves inside runner.sh.
if [[ -d "${RUNFILES_DIR:-}" ]]; then
  cp -R "${RUNFILES_DIR}/." "${TEST_TMPDIR}/mock_runfiles/"
else
  mkdir -p "${TEST_TMPDIR}/mock_runfiles/bazel_tools/tools/bash/runfiles"
  cp "$(rlocation bazel_tools/tools/bash/runfiles/runfiles.bash)" \
    "${TEST_TMPDIR}/mock_runfiles/bazel_tools/tools/bash/runfiles/runfiles.bash"
fi

cat >"${mock_rf}/Spec.tla" <<'EOF'
---- MODULE Spec ----
====
EOF
cat >"${mock_rf}/Spec.cfg" <<'EOF'
INIT Init
EOF
: >"${mock_rf}/tla2tools.jar"

cat >"${mock_rf}/rust_bin" <<'EOF'
#!/usr/bin/env bash
case "${MOCK_CASE}" in
  match)
    echo "Model checking completed. No error has been found."
    echo "10 states generated, 6 distinct states found, 0 states left on queue."
    echo "EXPECTED LINE"
    exit 0
    ;;
  distinct_mismatch)
    echo "Model checking completed. No error has been found."
    echo "10 states generated, 5 distinct states found, 0 states left on queue."
    exit 0
    ;;
  status_mismatch)
    echo "Error: Invariant Foo is violated."
    exit 12
    ;;
  violation_mismatch)
    echo "Error: Invariant InvB is violated."
    exit 12
    ;;
  rust_no_violation_tlc_violation)
    echo "Error: generic failure"
    exit 12
    ;;
  expect_output_missing_rust)
    echo "Model checking completed. No error has been found."
    echo "10 states generated, 6 distinct states found, 0 states left on queue."
    exit 0
    ;;
  rust_missing_completed_line)
    echo "10 states generated, 6 distinct states found, 0 states left on queue."
    exit 0
    ;;
  simulate_rust_missing_checked)
    echo "Finished in 01ms at (2026-01-01 00:00:00)"
    exit 0
    ;;
  simulate_rust_zero_checked | simulate_both_zero_checked)
    echo "Progress: 0 states checked."
    echo "Finished in 01ms at (2026-01-01 00:00:00)"
    exit 0
    ;;
  invariant_rust_missing_trace)
    echo "Error: Invariant InvA is violated."
    exit 12
    ;;
  property_rust_missing_trace)
    echo "Error: Action property PropA is violated."
    exit 13
    ;;
  deadlock_rust_missing_trace)
    echo "Error: Deadlock reached."
    exit 11
    ;;
  wrapped_eval_assert)
    echo "Error: TLC threw an unexpected exception."
    echo ": tlc2.tool.EvalException: The first argument of Assert evaluated to FALSE; the second argument was:"
    echo "BOOM"
    exit 14
    ;;
  flags_forwarded)
    echo "ARGS:$*:"
    echo "Model checking completed. No error has been found."
    echo "10 states generated, 6 distinct states found, 0 states left on queue."
    exit 0
    ;;
  tool_mode_1_header)
    echo "@!@!@STARTMSG 2110:1 @!@!@"
    echo "Invariant InvA is violated."
    echo "@!@!@ENDMSG 2110 @!@!@"
    echo "@!@!@STARTMSG 2217:4 @!@!@"
    echo "1: <Initial predicate>"
    echo "x = 0"
    echo "@!@!@ENDMSG 2217 @!@!@"
    exit 12
    ;;
  tool_init_inv_int)
    echo "@!@!@STARTMSG 2107:1 @!@!@"
    echo "Invariant InvA is violated by the initial state:"
    echo "x = 0"
    echo "@!@!@ENDMSG 2107 @!@!@"
    exit 12
    ;;
  dfid_distinct_match)
    echo "Model checking completed. No error has been found."
    echo "10 states generated, 6 distinct states found."
    exit 0
    ;;
esac
EOF
chmod +x "${mock_rf}/rust_bin"

cat >"${mock_rf}/java" <<'EOF'
#!/usr/bin/env bash
case "${MOCK_CASE}" in
  match | distinct_mismatch | status_mismatch | rust_missing_completed_line)
    echo "Model checking completed. No error has been found."
    echo "10 states generated, 6 distinct states found, 0 states left on queue."
    echo "EXPECTED LINE"
    exit 0
    ;;
  simulate_rust_missing_checked | simulate_rust_zero_checked)
    echo "Progress: 20 states checked."
    echo "Finished in 01ms at (2026-01-01 00:00:00)"
    exit 0
    ;;
  simulate_both_zero_checked)
    echo "Progress: 0 states checked."
    echo "Finished in 01ms at (2026-01-01 00:00:00)"
    exit 0
    ;;
  invariant_rust_missing_trace)
    echo "Error: Invariant InvA is violated."
    echo "State 1: <Initial predicate>"
    exit 12
    ;;
  property_rust_missing_trace)
    echo "Error: Action property PropA is violated."
    echo "State 1: <Initial predicate>"
    exit 13
    ;;
  deadlock_rust_missing_trace)
    echo "Error: Deadlock reached."
    echo "State 1: <Initial predicate>"
    exit 11
    ;;
  violation_mismatch | rust_no_violation_tlc_violation)
    echo "Error: Invariant InvA is violated."
    exit 12
    ;;
  expect_output_missing_rust)
    echo "Model checking completed. No error has been found."
    echo "10 states generated, 6 distinct states found, 0 states left on queue."
    echo "EXPECTED LINE"
    exit 0
    ;;
  wrapped_eval_assert)
    echo "Error: TLC threw an unexpected exception."
    echo ": tlc2.tool.EvalException: The first argument of Assert evaluated to FALSE; the second argument was:"
    echo "BOOM"
    exit 14
    ;;
  flags_forwarded)
    echo "ARGS:$*:"
    echo "Model checking completed. No error has been found."
    echo "10 states generated, 6 distinct states found, 0 states left on queue."
    exit 0
    ;;
  tool_mode_1_header)
    echo "@!@!@STARTMSG 2110:1 @!@!@"
    echo "Invariant InvA is violated."
    echo "@!@!@ENDMSG 2110 @!@!@"
    echo "@!@!@STARTMSG 2217:4 @!@!@"
    echo "1: <Initial predicate>"
    echo "x = 0"
    echo "@!@!@ENDMSG 2217 @!@!@"
    exit 12
    ;;
  tool_init_inv_int)
    echo "@!@!@STARTMSG 2107:1 @!@!@"
    echo "Invariant InvA is violated by the initial state:"
    echo "x = 0"
    echo "@!@!@ENDMSG 2107 @!@!@"
    exit 12
    ;;
  dfid_distinct_match)
    echo "Model checking completed. No error has been found."
    echo "10 states generated, 6 distinct states found."
    exit 0
    ;;
esac
EOF
chmod +x "${mock_rf}/java"

run_case() {
  local name="$1"
  local expect="$2"
  local expect_status="$3"
  local expect_substr="$4"
  local expect_out_arr="$5"
  local mode="${6:-check}"
  local engine="${7:-both}"
  local tlc_args="${8:-()}"

  local runner="${TEST_TMPDIR}/runner_${name}_${engine}.sh"
  python3 -c '
import sys, pathlib
tpl = pathlib.Path(sys.argv[1]).read_text()
ws = sys.argv[2]
expect = sys.argv[3]
expect_out = sys.argv[4]
mode = sys.argv[6]
engine = sys.argv[7]
tlc_args = sys.argv[8]
subs = {
    "%{label}": f"\"//tla:mock_{engine}\"",
    "%{engine}": f"\"{engine}\"",
    "%{java}": f"\"{ws}/mock/java\"",
    "%{jar}": f"\"{ws}/mock/tla2tools.jar\"",
    "%{rust_bin}": f"\"{ws}/mock/rust_bin\"",
    "%{spec}": f"\"{ws}/mock/Spec.tla\"",
    "%{config}": f"\"{ws}/mock/Spec.cfg\"",
    "%{tla_files}": f"(\"{ws}/mock/Spec.tla\")",
    "%{mode}": f"\"{mode}\"",
    "%{expect}": f"\"{expect}\"",
    "%{expect_violation_of}": "\"\"",
    "%{min_distinct_states}": "0",
    "%{compare_distinct_states}": "1",
    "%{expect_output}": expect_out,
    "%{jvm_args}": "()",
    "%{tlc_args}": tlc_args,
}
for k, v in subs.items():
    tpl = tpl.replace(k, v)
pathlib.Path(sys.argv[5]).write_text(tpl)
' "${tpl_path}" "${TEST_WORKSPACE}" "${expect}" "${expect_out_arr}" "${runner}" "${mode}" "${engine}" "${tlc_args}"
  chmod +x "${runner}"

  local work_tmp="${TEST_TMPDIR}/inner_tmp/${name}"
  local out_log="${TEST_TMPDIR}/${name}.log"
  mkdir -p "${work_tmp}"
  set +e
  (
    unset RUNFILES_MANIFEST_FILE
    export RUNFILES_DIR="${TEST_TMPDIR}/mock_runfiles"
    export TEST_TMPDIR="${work_tmp}"
    export MOCK_CASE="${name}"
    exec "${runner}"
  ) >"${out_log}" 2>&1
  local st=$?
  set -e

  if [[ "${st}" != "${expect_status}" ]]; then
    echo >&2 "FAIL case ${name}: expected exit ${expect_status}, got ${st}"
    cat >&2 "${out_log}"
    exit 1
  fi
  if ! grep -q -F -- "${expect_substr}" "${out_log}"; then
    echo >&2 "FAIL case ${name}: expected substring '${expect_substr}'"
    cat >&2 "${out_log}"
    exit 1
  fi
}

run_case match success 0 "tlc_test //tla:mock_both: PASS:" "('^EXPECTED LINE\$')"
run_case distinct_mismatch success 1 "engine mismatch: distinct state count differs: rust=5, tlc=6" "()"
run_case status_mismatch success 1 "engine mismatch: rust exited with status 12" "()"
run_case violation_mismatch invariant 1 "engine mismatch: violations differ" "()"
run_case rust_no_violation_tlc_violation invariant 1 "engine mismatch: violations differ (rust: none; tlc: invariant InvA violated)" "()"
run_case expect_output_missing_rust success 1 "Rust engine printed no line matching: ^EXPECTED LINE\$" "('^EXPECTED LINE\$')"
run_case rust_missing_completed_line success 1 "rust engine exited with status 0 but did not report that model checking completed" "()"
run_case simulate_rust_missing_checked success 1 "rust engine exited with status 0 but did not report how many states simulation checked" "()" simulate
run_case simulate_rust_zero_checked success 1 "rust engine checked 0 simulation states while tlc checked 20" "()" simulate
run_case simulate_both_zero_checked success 1 "rust engine checked 0 simulation states while tlc checked 0" "()" simulate
run_case invariant_rust_missing_trace invariant 1 "rust engine reported invariant violation without a counterexample trace (missing 'State 1:' or '1:')" "()"
run_case property_rust_missing_trace property 1 "rust engine reported property violation without a counterexample trace (missing 'State 1:' or '1:')" "()"
run_case deadlock_rust_missing_trace deadlock 1 "rust engine reported deadlock violation without a counterexample trace (missing 'State 1:' or '1:')" "()"
run_case invariant_rust_missing_trace invariant 1 "rust engine reported invariant violation without a counterexample trace (missing 'State 1:' or '1:')" "()" check rust
run_case simulate_rust_zero_checked success 1 "rust engine exited with status 0 but checked 0 simulation states" "()" simulate rust
run_case wrapped_eval_assert assert 0 "tlc_test //tla:mock_both: PASS:" "('^BOOM\$')"
run_case flags_forwarded success 0 "tlc_test //tla:mock_rust: PASS:" "('^ARGS:.*-difftrace -continue -coverage 1 -dump dot out\.dot -dfid 2 -maxSetSize 17 -view -terse')" check rust "('-difftrace' '-continue' '-coverage' '1' '-dump' 'dot' 'out.dot' '-dfid' '2' '-maxSetSize' '17' '-view' '-terse')"
run_case tool_mode_1_header invariant 0 "tlc_test //tla:mock_both: PASS:" "()" check both "('-tool')"
run_case tool_init_inv_int invariant 0 "tlc_test //tla:mock_both: PASS:" "()" check both "('-tool')"
run_case dfid_distinct_match success 0 "tlc_test //tla:mock_both: PASS:" "()" check both "('-dfid' '2')"

echo "PASS: all ENGINE=both and ENGINE=rust guards verified"
