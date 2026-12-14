#!/usr/bin/env bash
#
# Dedicated 2-node cluster -simulate runner for W06_CacheCoherenceSim.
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

ENGINE="rust"
SKIP_REASON=""
SPEC=""
CONFIG=""
RUST_BIN=""
NODES=2

while (( $# > 0 )); do
  arg="$1"
  shift
  case "${arg}" in
    --engine=*) ENGINE="${arg#--engine=}" ;;
    --skip-reason=*) SKIP_REASON="${arg#--skip-reason=}" ;;
    --spec=*) SPEC="${arg#--spec=}" ;;
    --config=*) CONFIG="${arg#--config=}" ;;
    --rust-bin=*) RUST_BIN="${arg#--rust-bin=}" ;;
    *)
      echo >&2 "w06_cluster_sim_runner: FAIL: unknown argument: ${arg}"
      exit 2
      ;;
  esac
done

if [[ -n "${SKIP_REASON}" ]]; then
  echo "w06_cluster_sim: SKIP: ${SKIP_REASON} (engine=${ENGINE})"
  exit 0
fi

if [[ -z "${SPEC}" || -z "${CONFIG}" || -z "${RUST_BIN}" ]]; then
  echo >&2 "w06_cluster_sim_runner: FAIL: missing --spec, --config, or --rust-bin"
  exit 2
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
    echo >&2 "w06_cluster_sim_runner: FAIL: runfile not found: ${raw}"
    exit 2
  fi
  printf '%s\n' "${path}"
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
  TEST_TMPDIR="$(mktemp -d "${TMPDIR:-/tmp}/w06_cluster_sim.XXXXXX")"
  OWNED_TMPDIR="${TEST_TMPDIR}"
fi

CHILD_PIDS=()
# shellcheck disable=SC2329
cleanup() {
  local pid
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

rust_bin="$(runfile "${RUST_BIN}")"
spec_path="$(runfile "${SPEC}")"
config_path="$(runfile "${CONFIG}")"
spec_file="${SPEC##*/}"
module_name="${spec_file%.tla}"
config_name="${CONFIG##*/}"

root="${TEST_TMPDIR}/w06_cluster_sim"
rm -rf "${root}"
mkdir -p "${root}"

cluster_addrs="$(allocate_ports "${NODES}")"
echo "=== w06_cluster_sim [engine=${ENGINE}, nodes=${NODES}, addrs=${cluster_addrs}] ==="

i=0
while (( i < NODES )); do
  node_dir="${root}/node_${i}"
  node_log="${root}/node_${i}.log"
  mkdir -p "${node_dir}"
  cp "${spec_path}" "${node_dir}/${spec_file}"
  cp "${config_path}" "${node_dir}/${config_name}"
  (
    cd "${node_dir}" && exec "${rust_bin}" \
      -config "${config_name}" \
      -workers 1 \
      -deadlock \
      --cluster-nodes "${cluster_addrs}" \
      --node-id "${i}" \
      --cluster-batch-size 64 \
      -simulate num=4 \
      -depth 5 \
      -seed 11 \
      "${module_name}"
  ) >"${node_log}" 2>&1 &
  CHILD_PIDS+=("$!")
  i=$(( i + 1 ))
done

node_exits=()
i=0
while (( i < NODES )); do
  rc=0
  wait "${CHILD_PIDS[$i]}" || rc=$?
  node_exits+=("${rc}")
  i=$(( i + 1 ))
done
CHILD_PIDS=()

i=0
while (( i < NODES )); do
  echo "--- node ${i} (exit ${node_exits[$i]}) ---"
  cat "${root}/node_${i}.log"
  if [[ "${node_exits[$i]}" != 0 ]]; then
    echo "w06_cluster_sim: FAIL: node ${i} exited with ${node_exits[$i]}, expected 0"
    exit 1
  fi
  i=$(( i + 1 ))
done

if ! grep -q -E -- "Progress:" "${root}/node_0.log"; then
  echo "w06_cluster_sim: FAIL: node 0 did not print simulation Progress: output"
  exit 1
fi

echo "w06_cluster_sim: PASS"
exit 0
