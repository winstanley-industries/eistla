#!/usr/bin/env bash
#
# Acceptance multi-node loopback cluster test runner for //tests/acceptance:defs.bzl.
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
NODES=3
WORKERS_PER_NODE=1
BATCH_SIZE=256
CHECK_DEADLOCK=0
TLC_COMPATIBLE=1
EXPECT_EXIT_CODE=0
MIN_DISTINCT_STATES=0
SKIP_REASON=""
SPEC=""
CONFIG=""
RUST_BIN=""
JAVA_BIN=""
JAR=""
E2E_TIMEOUT="${E2E_TIMEOUT:-}"

MODULES=()
CLI_ARGS=()
EXPECT_OUTPUT=()

while (( $# > 0 )); do
  arg="$1"
  shift
  case "${arg}" in
    --label=*) LABEL="${arg#--label=}" ;;
    --engine=*) ENGINE="${arg#--engine=}" ;;
    --nodes=*) NODES="${arg#--nodes=}" ;;
    --workers-per-node=*) WORKERS_PER_NODE="${arg#--workers-per-node=}" ;;
    --batch-size=*) BATCH_SIZE="${arg#--batch-size=}" ;;
    --check-deadlock=*) CHECK_DEADLOCK="${arg#--check-deadlock=}" ;;
    --tlc-compatible=*) TLC_COMPATIBLE="${arg#--tlc-compatible=}" ;;
    --expect-exit-code=*) EXPECT_EXIT_CODE="${arg#--expect-exit-code=}" ;;
    --min-distinct-states=*) MIN_DISTINCT_STATES="${arg#--min-distinct-states=}" ;;
    --skip-reason=*) SKIP_REASON="${arg#--skip-reason=}" ;;
    --spec=*) SPEC="${arg#--spec=}" ;;
    --config=*) CONFIG="${arg#--config=}" ;;
    --module=*) MODULES+=("${arg#--module=}") ;;
    --rust-bin=*) RUST_BIN="${arg#--rust-bin=}" ;;
    --java=*) JAVA_BIN="${arg#--java=}" ;;
    --jar=*) JAR="${arg#--jar=}" ;;
    --cli-arg=*) CLI_ARGS+=("${arg#--cli-arg=}") ;;
    --expect-output=*) EXPECT_OUTPUT+=("${arg#--expect-output=}") ;;
    *)
      echo >&2 "acceptance_cluster_test ${LABEL}: FAIL: harness error: unknown argument: ${arg}"
      exit 2
      ;;
  esac
done

die() {
  echo >&2
  echo >&2 "acceptance_cluster_test ${LABEL}: FAIL: harness error: $*"
  exit 2
}

fail_test() {
  echo
  echo "acceptance_cluster_test ${LABEL}: FAIL: $*"
  exit 1
}

if [[ -n "${SKIP_REASON}" ]]; then
  echo "acceptance_cluster_test ${LABEL}: SKIP: ${SKIP_REASON} (engine=${ENGINE})"
  exit 0
fi

if [[ -z "${SPEC}" || -z "${CONFIG}" ]]; then
  die "missing --spec or --config"
fi
if [[ -n "${E2E_TIMEOUT}" ]] && ! [[ "${E2E_TIMEOUT}" =~ ^[1-9][0-9]*$ ]]; then
  die "invalid E2E_TIMEOUT (expected positive integer seconds): ${E2E_TIMEOUT}"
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
  for file in "${SPEC}" "${CONFIG}" ${MODULES[@]+"${MODULES[@]}"}; do
    src="$(runfile "${file}")"
    dst="${target_dir}/${file##*/}"
    if [[ -e "${dst}" ]]; then
      die "two staged files are both named ${file##*/}"
    fi
    cp "${src}" "${dst}"
  done
}

extract_distinct() {
  sed -n -E 's/^[0-9,]+ states generated, ([0-9,]+) distinct states found, [0-9,]+ states left on queue\.$/\1/p' "$1" | tail -n 1 | tr -d ','
}

allocate_ports() {
  local count="$1"
  python3 -c '
import socket, sys
n = int(sys.argv[1])
socks = []
addrs = []
for _ in range(n):
    s = socket.socket(socket.AF_INET, socket.SOCK_STREAM)
    s.bind(("127.0.0.1", 0))
    addrs.append(f"127.0.0.1:{s.getsockname()[1]}")
    socks.append(s)
for s in socks:
    s.close()
print(",".join(addrs))
' "${count}"
}

OWNED_TMPDIR=""
if [[ -z "${TEST_TMPDIR:-}" ]]; then
  TEST_TMPDIR="$(mktemp -d "${TMPDIR:-/tmp}/acceptance_cluster_test.XXXXXX")"
  OWNED_TMPDIR="${TEST_TMPDIR}"
fi

CHILD_PIDS=()
WATCHDOG_PID=""
# shellcheck disable=SC2329
cleanup() {
  local pid
  if [[ -n "${WATCHDOG_PID}" ]] && kill -0 "${WATCHDOG_PID}" 2>/dev/null; then
    kill "${WATCHDOG_PID}" 2>/dev/null || true
  fi
  for pid in ${CHILD_PIDS[@]+"${CHILD_PIDS[@]}"}; do
    if kill -0 "${pid}" 2>/dev/null; then
      kill "${pid}" 2>/dev/null || true
    fi
  done
  wait 2>/dev/null || true
  if [[ -n "${OWNED_TMPDIR}" ]]; then
    rm -rf "${OWNED_TMPDIR}"
  fi
}
trap cleanup EXIT

root="${TEST_TMPDIR}/acceptance_cluster"
rm -rf "${root}"
mkdir -p "${root}"

spec_file="${SPEC##*/}"
module_name="${spec_file%.tla}"
config_name="${CONFIG##*/}"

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
      echo "acceptance_cluster_test ${LABEL}: SKIP: not-supported-in-tlc-v1.7.4 (engine=tlc)"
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

rust_distinct=""
tlc_distinct=""

if (( run_rust )); then
  if [[ -z "${RUST_BIN}" ]]; then
    die "missing --rust-bin for cluster execution"
  fi
  rust_bin="$(runfile "${RUST_BIN}")"
  cluster_addrs="$(allocate_ports "${NODES}")"
  echo "=== acceptance_cluster_test ${LABEL} [engine=rust, nodes=${NODES}, workers=${WORKERS_PER_NODE}, addrs=${cluster_addrs}] ==="

  deadlock_args=()
  if [[ "${CHECK_DEADLOCK}" == 0 ]]; then
    deadlock_args=(-deadlock)
  fi

  i=0
  while (( i < NODES )); do
    node_dir="${root}/node_${i}"
    node_log="${root}/node_${i}.log"
    stage_dir "${node_dir}"
    (
      cd "${node_dir}" && exec "${rust_bin}" \
        -config "${config_name}" \
        -workers "${WORKERS_PER_NODE}" \
        ${deadlock_args[@]+"${deadlock_args[@]}"} \
        --cluster-nodes "${cluster_addrs}" \
        --node-id "${i}" \
        --cluster-batch-size "${BATCH_SIZE}" \
        ${CLI_ARGS[@]+"${CLI_ARGS[@]}"} \
        "${module_name}"
    ) >"${node_log}" 2>&1 &
    CHILD_PIDS+=("$!")
    i=$(( i + 1 ))
  done

  rust_timeout_flag="${root}/rust_timeout.flag"
  rm -f "${rust_timeout_flag}"
  if [[ -n "${E2E_TIMEOUT}" ]]; then
    (
      spid=""
      # shellcheck disable=SC2329
      on_term() {
        if [[ -n "${spid}" ]] && kill -0 "${spid}" 2>/dev/null; then
          kill "${spid}" 2>/dev/null || true
        fi
        exit 0
      }
      trap on_term TERM INT
      sleep "${E2E_TIMEOUT}" &
      spid=$!
      wait "${spid}" || exit 0
      : > "${rust_timeout_flag}"
      for pid in "${CHILD_PIDS[@]}"; do
        if kill -0 "${pid}" 2>/dev/null; then
          kill "${pid}" 2>/dev/null || true
        fi
      done
    ) &
    WATCHDOG_PID="$!"
  fi

  node_exits=()
  i=0
  while (( i < NODES )); do
    rc=0
    wait "${CHILD_PIDS[$i]}" || rc=$?
    node_exits+=("${rc}")
    i=$(( i + 1 ))
  done
  CHILD_PIDS=()
  if [[ -n "${WATCHDOG_PID}" ]]; then
    if kill -0 "${WATCHDOG_PID}" 2>/dev/null; then
      kill "${WATCHDOG_PID}" 2>/dev/null || true
    fi
    wait "${WATCHDOG_PID}" 2>/dev/null || true
    WATCHDOG_PID=""
  fi

  i=0
  while (( i < NODES )); do
    echo "--- node ${i} (exit ${node_exits[$i]}) ---"
    cat "${root}/node_${i}.log"
    i=$(( i + 1 ))
  done

  if [[ -n "${E2E_TIMEOUT}" && -e "${rust_timeout_flag}" ]]; then
    fail_test "cluster timed out after ${E2E_TIMEOUT}s"
  fi

  i=0
  while (( i < NODES )); do
    if [[ "${node_exits[$i]}" != "${EXPECT_EXIT_CODE}" ]]; then
      fail_test "cluster node ${i} exited with ${node_exits[$i]}; expected ${EXPECT_EXIT_CODE}"
    fi
    i=$(( i + 1 ))
  done

  node0_log="${root}/node_0.log"
  for pat in ${EXPECT_OUTPUT[@]+"${EXPECT_OUTPUT[@]}"}; do
    rc=0
    grep -q -E -- "${pat}" "${node0_log}" || rc=$?
    if (( rc == 1 )); then
      fail_test "node 0 output did not match expect_output regex: ${pat}"
    elif (( rc > 1 )); then
      die "grep error (${rc}) for expect_output regex: ${pat}"
    fi
  done

  if [[ "${EXPECT_EXIT_CODE}" == 0 ]]; then
    rust_distinct="$(extract_distinct "${node0_log}")"
    if [[ -z "${rust_distinct}" ]]; then
      fail_test "node 0 exited 0 but did not print distinct state count"
    fi
    if (( rust_distinct < MIN_DISTINCT_STATES )); then
      fail_test "cluster found ${rust_distinct} distinct states; expected >= ${MIN_DISTINCT_STATES}"
    fi
  elif (( MIN_DISTINCT_STATES > 0 )); then
    rust_distinct="$(extract_distinct "${node0_log}")"
    if [[ -z "${rust_distinct}" ]] || (( rust_distinct < MIN_DISTINCT_STATES )); then
      fail_test "cluster distinct states '${rust_distinct:-0}' < min_distinct_states=${MIN_DISTINCT_STATES}"
    fi
  fi

  if [[ "${EXPECT_EXIT_CODE}" == 11 || "${EXPECT_EXIT_CODE}" == 12 || "${EXPECT_EXIT_CODE}" == 13 ]]; then
    if ! grep -q '^State 1:' "${node0_log}"; then
      fail_test "cluster node 0 exited with ${EXPECT_EXIT_CODE} without a counterexample trace (missing 'State 1:')"
    fi
  fi
fi

if (( run_tlc )); then
  if [[ -z "${JAVA_BIN}" || -z "${JAR}" ]]; then
    die "missing --java or --jar for tlc execution"
  fi
  java="$(runfile "${JAVA_BIN}")"
  jar="$(runfile "${JAR}")"
  tlc_work="${root}/tlc_work"
  tlc_meta="${root}/tlc_meta"
  tlc_tmp="${root}/tlc_tmp"
  tlc_home="${root}/tlc_home"
  tlc_log="${root}/tlc.log"
  stage_dir "${tlc_work}"
  mkdir -p "${tlc_meta}" "${tlc_tmp}" "${tlc_home}/.tlaplus"
  echo NO_STATISTICS >"${tlc_home}/.tlaplus/esc.txt"

  deadlock_args=()
  if [[ "${CHECK_DEADLOCK}" == 0 ]]; then
    deadlock_args=(-deadlock)
  fi

  tlc_cmd=(
    "${java}"
    -XX:-UsePerfData
    "-Djava.io.tmpdir=${tlc_tmp}"
    "-Duser.home=${tlc_home}"
    "-Dutil.ExecutionStatisticsCollector.id=NO_STATISTICS"
    -cp "${jar}"
    tlc2.TLC
    -config "${config_name}"
    -metadir "${tlc_meta}"
    -workers "${WORKERS_PER_NODE}"
    -cleanup
    ${deadlock_args[@]+"${deadlock_args[@]}"}
    ${CLI_ARGS[@]+"${CLI_ARGS[@]}"}
    "${module_name}"
  )

  echo "=== acceptance_cluster_test ${LABEL} [engine=tlc] ==="
  if [[ -n "${E2E_TIMEOUT}" ]]; then
    tlc_timeout_flag="${root}/tlc_timeout.flag"
    rm -f "${tlc_timeout_flag}"
    (cd "${tlc_work}" && exec "${tlc_cmd[@]}") >"${tlc_log}" 2>&1 &
    tlc_pid="$!"
    CHILD_PIDS+=("${tlc_pid}")
    (
      spid=""
      # shellcheck disable=SC2329
      on_term() {
        if [[ -n "${spid}" ]] && kill -0 "${spid}" 2>/dev/null; then
          kill "${spid}" 2>/dev/null || true
        fi
        exit 0
      }
      trap on_term TERM INT
      sleep "${E2E_TIMEOUT}" &
      spid=$!
      wait "${spid}" || exit 0
      : > "${tlc_timeout_flag}"
      if kill -0 "${tlc_pid}" 2>/dev/null; then
        kill "${tlc_pid}" 2>/dev/null || true
      fi
    ) &
    WATCHDOG_PID="$!"
    tlc_exit=0
    wait "${tlc_pid}" || tlc_exit=$?
    CHILD_PIDS=()
    if [[ -n "${WATCHDOG_PID}" ]]; then
      if kill -0 "${WATCHDOG_PID}" 2>/dev/null; then
        kill "${WATCHDOG_PID}" 2>/dev/null || true
      fi
      wait "${WATCHDOG_PID}" 2>/dev/null || true
      WATCHDOG_PID=""
    fi
    cat "${tlc_log}"
    if [[ -e "${tlc_timeout_flag}" ]]; then
      fail_test "tlc timed out after ${E2E_TIMEOUT}s"
    fi
  else
    set +e
    (cd "${tlc_work}" && exec "${tlc_cmd[@]}") 2>&1 | tee "${tlc_log}"
    tlc_exit=${PIPESTATUS[0]}
    set -e
  fi

  if [[ "${tlc_exit}" != "${EXPECT_EXIT_CODE}" ]]; then
    fail_test "tlc exited with ${tlc_exit}; expected ${EXPECT_EXIT_CODE}"
  fi

  for pat in ${EXPECT_OUTPUT[@]+"${EXPECT_OUTPUT[@]}"}; do
    rc=0
    grep -q -E -- "${pat}" "${tlc_log}" || rc=$?
    if (( rc == 1 )); then
      fail_test "tlc output did not match expect_output regex: ${pat}"
    elif (( rc > 1 )); then
      die "grep error (${rc}) for expect_output regex: ${pat}"
    fi
  done

  if [[ "${EXPECT_EXIT_CODE}" == 0 ]]; then
    tlc_distinct="$(extract_distinct "${tlc_log}")"
    if [[ -z "${tlc_distinct}" ]]; then
      fail_test "tlc exited 0 but did not print distinct state count"
    fi
    if (( tlc_distinct < MIN_DISTINCT_STATES )); then
      fail_test "tlc found ${tlc_distinct} distinct states; expected >= ${MIN_DISTINCT_STATES}"
    fi
    if (( run_rust )) && [[ "${rust_distinct}" != "${tlc_distinct}" ]]; then
      fail_test "distinct state count mismatch: cluster=${rust_distinct}, tlc=${tlc_distinct}"
    fi
  fi

  if [[ "${EXPECT_EXIT_CODE}" == 11 || "${EXPECT_EXIT_CODE}" == 12 || "${EXPECT_EXIT_CODE}" == 13 ]]; then
    if ! grep -q '^State 1:' "${tlc_log}"; then
      fail_test "tlc exited with ${EXPECT_EXIT_CODE} without a counterexample trace (missing 'State 1:')"
    fi
  fi
fi

echo
echo "acceptance_cluster_test ${LABEL}: PASS"
exit 0
