#!/usr/bin/env bash
#
# Acceptance CLI test runner for //tests/acceptance:defs.bzl (acceptance_cli_test).
# Must stay compatible with bash 3.2 (macOS /bin/bash) and pass shellcheck.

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

LABEL=""
ENGINE="rust"
IS_COMPILED=0
TLC_COMPATIBLE=0
CHECK_DISTINCT_STATES=0
SKIP_REASON=""
SPEC=""
CONFIG=""
RUST_BIN=""
JAVA_BIN=""
JAR=""

MODULES=()
DATA_RELS=()
ENV_VARS=()
CLI_ARGS=()
EISTLA_ARGS=()
TLC_ARGS=()
EXPECT_EXIT_CODES=()
TLC_EXPECT_EXIT_CODES=()
EXPECT_OUTPUT=()
FORBID_OUTPUT=()
EXPECT_FILES=()

while (( $# > 0 )); do
  arg="$1"
  shift
  case "${arg}" in
    --label=*) LABEL="${arg#--label=}" ;;
    --engine=*) ENGINE="${arg#--engine=}" ;;
    --is-compiled=*) IS_COMPILED="${arg#--is-compiled=}" ;;
    --tlc-compatible=*) TLC_COMPATIBLE="${arg#--tlc-compatible=}" ;;
    --check-distinct-states-match=*) CHECK_DISTINCT_STATES="${arg#--check-distinct-states-match=}" ;;
    --skip-reason=*) SKIP_REASON="${arg#--skip-reason=}" ;;
    --spec=*) SPEC="${arg#--spec=}" ;;
    --config=*) CONFIG="${arg#--config=}" ;;
    --module=*) MODULES+=("${arg#--module=}") ;;
    --data-rel=*) DATA_RELS+=("${arg#--data-rel=}") ;;
    --env=*) ENV_VARS+=("${arg#--env=}") ;;
    --rust-bin=*) RUST_BIN="${arg#--rust-bin=}" ;;
    --java=*) JAVA_BIN="${arg#--java=}" ;;
    --jar=*) JAR="${arg#--jar=}" ;;
    --cli-arg=*) CLI_ARGS+=("${arg#--cli-arg=}") ;;
    --eistla-arg=*) EISTLA_ARGS+=("${arg#--eistla-arg=}") ;;
    --tlc-arg=*) TLC_ARGS+=("${arg#--tlc-arg=}") ;;
    --expect-exit-code=*) EXPECT_EXIT_CODES+=("${arg#--expect-exit-code=}") ;;
    --tlc-expect-exit-code=*) TLC_EXPECT_EXIT_CODES+=("${arg#--tlc-expect-exit-code=}") ;;
    --expect-output=*) EXPECT_OUTPUT+=("${arg#--expect-output=}") ;;
    --forbid-output=*) FORBID_OUTPUT+=("${arg#--forbid-output=}") ;;
    --expect-file=*) EXPECT_FILES+=("${arg#--expect-file=}") ;;
    *)
      echo >&2 "acceptance_cli_test ${LABEL}: FAIL: harness error: unknown argument: ${arg}"
      exit 2
      ;;
  esac
done

die() {
  echo >&2
  echo >&2 "acceptance_cli_test ${LABEL}: FAIL: harness error: $*"
  exit 2
}

fail_test() {
  echo
  echo "acceptance_cli_test ${LABEL}: FAIL: $*"
  exit 1
}

if [[ -n "${SKIP_REASON}" ]]; then
  echo "acceptance_cli_test ${LABEL}: SKIP: ${SKIP_REASON} (engine=${ENGINE})"
  exit 0
fi

if [[ -z "${SPEC}" ]]; then
  die "missing --spec"
fi
if (( ${#EXPECT_EXIT_CODES[@]} == 0 )); then
  EXPECT_EXIT_CODES=(0)
fi

runfile() {
  local raw="$1"
  local stripped="${raw#../}"
  local path=""
  path="$(rlocation "${stripped}" || true)"
  if [[ -z "${path}" || ! -e "${path}" ]]; then
    if [[ -n "${TEST_WORKSPACE:-}" ]]; then
      path="$(rlocation "${TEST_WORKSPACE}/${stripped}" || true)"
    fi
  fi
  if [[ -z "${path}" || ! -e "${path}" ]]; then
    die "runfile not found: ${raw}"
  fi
  printf '%s\n' "${path}"
}

stage_dir() {
  local target_dir="$1"
  mkdir -p "${target_dir}"
  local file src dst
  local all_files=("${SPEC}" ${MODULES[@]+"${MODULES[@]}"})
  if [[ -n "${CONFIG}" ]]; then
    all_files+=("${CONFIG}")
  fi
  for file in "${all_files[@]}"; do
    src="$(runfile "${file}")"
    dst="${target_dir}/${file##*/}"
    if [[ -e "${dst}" ]]; then
      die "two staged files are both named ${file##*/}"
    fi
    cp "${src}" "${dst}"
  done
  local pair rel_path raw_label
  for pair in ${DATA_RELS[@]+"${DATA_RELS[@]}"}; do
    rel_path="${pair%%=*}"
    raw_label="${pair#*=}"
    src="$(runfile "${raw_label}")"
    dst="${target_dir}/${rel_path}"
    mkdir -p "$(dirname "${dst}")"
    cp "${src}" "${dst}"
  done
}

code_in_list() {
  local needle="$1"
  shift
  local item
  for item in "$@"; do
    if [[ "${item}" == "${needle}" ]]; then
      return 0
    fi
  done
  return 1
}

extract_distinct() {
  sed -n -E 's/^[0-9,]+ states generated, ([0-9,]+) distinct states found, [0-9,]+ states left on queue\.$/\1/p' "$1" | tail -n 1 | tr -d ','
}

check_assertions() {
  local who="$1"
  local work_dir="$2"
  local log_file="$3"
  local pat rc rel

  for pat in ${EXPECT_OUTPUT[@]+"${EXPECT_OUTPUT[@]}"}; do
    rc=0
    grep -q -E -- "${pat}" "${log_file}" || rc=$?
    if (( rc == 1 )); then
      fail_test "${who} output did not match expect_output regex: ${pat}"
    elif (( rc > 1 )); then
      die "grep error (${rc}) for expect_output regex: ${pat}"
    fi
  done

  for pat in ${FORBID_OUTPUT[@]+"${FORBID_OUTPUT[@]}"}; do
    rc=0
    grep -q -E -- "${pat}" "${log_file}" || rc=$?
    if (( rc == 0 )); then
      fail_test "${who} output matched forbidden regex: ${pat}"
    elif (( rc > 1 )); then
      die "grep error (${rc}) for forbid_output regex: ${pat}"
    fi
  done

  for rel in ${EXPECT_FILES[@]+"${EXPECT_FILES[@]}"}; do
    if [[ ! -e "${work_dir}/${rel}" ]]; then
      fail_test "${who} did not create expected file: ${rel}"
    fi
  done
}

OWNED_TMPDIR=""
if [[ -z "${TEST_TMPDIR:-}" ]]; then
  TEST_TMPDIR="$(mktemp -d "${TMPDIR:-/tmp}/acceptance_cli_test.XXXXXX")"
  OWNED_TMPDIR="${TEST_TMPDIR}"
fi
# shellcheck disable=SC2329
cleanup() {
  if [[ -n "${OWNED_TMPDIR}" ]]; then
    rm -rf "${OWNED_TMPDIR}"
  fi
}
trap cleanup EXIT

root="${TEST_TMPDIR}/acceptance_cli"
rm -rf "${root}"
mkdir -p "${root}"

spec_file="${SPEC##*/}"
module_name="${spec_file%.tla}"
config_name=""
if [[ -n "${CONFIG}" ]]; then
  config_name="${CONFIG##*/}"
fi

run_rust_check() {
  local work_dir="$1"
  local out_log="$2"
  local cmd=()
  if [[ "${IS_COMPILED}" == 1 ]]; then
    cmd=("${rust_bin}")
  else
    cmd=("${rust_bin}" check)
  fi
  if [[ -n "${config_name}" ]]; then
    cmd+=(-config "${config_name}")
  fi
  cmd+=(
    ${CLI_ARGS[@]+"${CLI_ARGS[@]}"}
    ${EISTLA_ARGS[@]+"${EISTLA_ARGS[@]}"}
    "${module_name}"
  )

  echo "=== acceptance_cli_test ${LABEL} [engine=rust] ==="
  printf '  cwd: %s\n  cmd:' "${work_dir}"
  printf ' %q' "${cmd[@]}"
  printf '\n\n'

  local env_args=()
  if [[ -n "${JAVA_BIN}" ]]; then
    local java_abs
    java_abs="$(runfile "${JAVA_BIN}")"
    env_args+=("PATH=$(dirname "${java_abs}"):${PATH}")
  fi
  local kv
  for kv in ${ENV_VARS[@]+"${ENV_VARS[@]}"}; do
    env_args+=("${kv}")
  done

  if (( ${#env_args[@]} > 0 )); then
    (cd "${work_dir}" && exec env "${env_args[@]}" "${cmd[@]}") 2>&1 | tee "${out_log}"
  else
    (cd "${work_dir}" && exec "${cmd[@]}") 2>&1 | tee "${out_log}"
  fi
  return "${PIPESTATUS[0]}"
}

run_tlc_check() {
  local work_dir="$1"
  local out_log="$2"
  local meta="${root}/tlc_meta"
  local jtmp="${root}/tlc_tmp"
  local home="${root}/tlc_home"
  mkdir -p "${meta}" "${jtmp}" "${home}/.tlaplus"
  echo NO_STATISTICS >"${home}/.tlaplus/esc.txt"

  local cmd=(
    "${java}"
    -XX:-UsePerfData
    "-Djava.io.tmpdir=${jtmp}"
    "-Duser.home=${home}"
    "-Dutil.ExecutionStatisticsCollector.id=NO_STATISTICS"
    -cp "${jar}"
    tlc2.TLC
  )
  if [[ -n "${config_name}" ]]; then
    cmd+=(-config "${config_name}")
  fi
  cmd+=(
    -metadir "${meta}"
    ${CLI_ARGS[@]+"${CLI_ARGS[@]}"}
    ${TLC_ARGS[@]+"${TLC_ARGS[@]}"}
    "${module_name}"
  )

  echo "=== acceptance_cli_test ${LABEL} [engine=tlc] ==="
  printf '  cwd: %s\n  cmd:' "${work_dir}"
  printf ' %q' "${cmd[@]}"
  printf '\n\n'

  if (( ${#ENV_VARS[@]} > 0 )); then
    (cd "${work_dir}" && exec env "${ENV_VARS[@]}" "${cmd[@]}") 2>&1 | tee "${out_log}"
  else
    (cd "${work_dir}" && exec "${cmd[@]}") 2>&1 | tee "${out_log}"
  fi
  return "${PIPESTATUS[0]}"
}

run_rust=0
run_tlc=0
case "${ENGINE}" in
  rust)
    run_rust=1
    ;;
  tlc)
    if [[ "${TLC_COMPATIBLE}" == 1 ]]; then
      run_tlc=1
    else
      echo "acceptance_cli_test ${LABEL}: SKIP: not-supported-in-tlc-v1.7.4 (engine=tlc)"
      exit 0
    fi
    ;;
  both)
    run_rust=1
    if [[ "${TLC_COMPATIBLE}" == 1 ]]; then
      run_tlc=1
    fi
    ;;
  *)
    die "unknown engine: ${ENGINE}"
    ;;
esac

rust_exit=""
tlc_exit=""
rust_work="${root}/rust_work"
tlc_work="${root}/tlc_work"
rust_log="${root}/rust.log"
tlc_log="${root}/tlc.log"

if (( run_rust )); then
  if [[ -z "${RUST_BIN}" ]]; then
    die "missing --rust-bin for rust execution"
  fi
  rust_bin="$(runfile "${RUST_BIN}")"
  stage_dir "${rust_work}"
  set +e
  run_rust_check "${rust_work}" "${rust_log}"
  rust_exit=$?
  set -e

  if ! code_in_list "${rust_exit}" "${EXPECT_EXIT_CODES[@]}"; then
    fail_test "rust exited with ${rust_exit}; expected one of: ${EXPECT_EXIT_CODES[*]}"
  fi
  check_assertions "rust" "${rust_work}" "${rust_log}"
fi

if (( run_tlc )); then
  if [[ -z "${JAVA_BIN}" || -z "${JAR}" ]]; then
    die "missing --java or --jar for tlc execution"
  fi
  java="$(runfile "${JAVA_BIN}")"
  jar="$(runfile "${JAR}")"
  stage_dir "${tlc_work}"
  set +e
  run_tlc_check "${tlc_work}" "${tlc_log}"
  tlc_exit=$?
  set -e

  tlc_allowed=("${EXPECT_EXIT_CODES[@]}")
  if (( ${#TLC_EXPECT_EXIT_CODES[@]} > 0 )); then
    tlc_allowed=("${TLC_EXPECT_EXIT_CODES[@]}")
  fi
  if ! code_in_list "${tlc_exit}" "${tlc_allowed[@]}"; then
    fail_test "tlc exited with ${tlc_exit}; expected one of: ${tlc_allowed[*]}"
  fi
  check_assertions "tlc" "${tlc_work}" "${tlc_log}"
fi

if (( run_rust && run_tlc )); then
  if (( ${#TLC_EXPECT_EXIT_CODES[@]} == 0 )) && [[ "${rust_exit}" != "${tlc_exit}" ]]; then
    fail_test "engine exit code mismatch: rust=${rust_exit}, tlc=${tlc_exit}"
  fi
  if [[ "${CHECK_DISTINCT_STATES}" == 1 ]]; then
    rust_distinct="$(extract_distinct "${rust_log}")"
    tlc_distinct="$(extract_distinct "${tlc_log}")"
    if [[ -z "${rust_distinct}" ]]; then
      fail_test "rust did not print distinct state count"
    fi
    if [[ -z "${tlc_distinct}" ]]; then
      fail_test "tlc did not print distinct state count"
    fi
    if [[ "${rust_distinct}" != "${tlc_distinct}" ]]; then
      fail_test "distinct state count mismatch: rust=${rust_distinct}, tlc=${tlc_distinct}"
    fi
  fi
fi

echo
echo "acceptance_cli_test ${LABEL}: PASS"
exit 0
