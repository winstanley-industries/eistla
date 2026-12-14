#!/usr/bin/env bash
#
# Discriminating -difftrace E2E test: verifies unchanged variables are omitted
# in intermediate states and printed in State 1 and the final violating state.
# Compatible with bash 3.2 (macOS /bin/bash) and shellcheck.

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

ENGINE="rust"
SPEC=""
CONFIG=""
RUST_BIN=""
JAVA_BIN=""
JAR=""

while (( $# > 0 )); do
  arg="$1"
  shift
  case "${arg}" in
    --engine=*) ENGINE="${arg#--engine=}" ;;
    --spec=*) SPEC="${arg#--spec=}" ;;
    --config=*) CONFIG="${arg#--config=}" ;;
    --rust-bin=*) RUST_BIN="${arg#--rust-bin=}" ;;
    --java=*) JAVA_BIN="${arg#--java=}" ;;
    --jar=*) JAR="${arg#--jar=}" ;;
    *)
      echo >&2 "difftrace_test: unknown arg: ${arg}"
      exit 2
      ;;
  esac
done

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
    echo >&2 "difftrace_test: runfile not found: ${raw}"
    exit 2
  fi
  printf '%s\n' "${path}"
}

if [[ -z "${TEST_TMPDIR:-}" ]]; then
  TEST_TMPDIR="$(mktemp -d "${TMPDIR:-/tmp}/difftrace_test.XXXXXX")"
  trap 'rm -rf "${TEST_TMPDIR}"' EXIT
fi

root="${TEST_TMPDIR}/difftrace"
rm -rf "${root}"
mkdir -p "${root}"

spec_src="$(runfile "${SPEC}")"
cfg_src="$(runfile "${CONFIG}")"
spec_file="${SPEC##*/}"
cfg_file="${CONFIG##*/}"
module_name="${spec_file%.tla}"

verify_difftrace_log() {
  local who="$1"
  local log_file="$2"

  local pat
  for pat in "Invariant Safe is violated" "State 1:" "State 2:" "State 3:" "State 4:" "x = 0" "x = 1" "x = 2" "x = 3"; do
    if ! grep -q -E -- "${pat}" "${log_file}"; then
      cat "${log_file}"
      echo >&2 "${who} -difftrace output missing expected pattern: ${pat}"
      return 1
    fi
  done

  local y_count
  y_count="$(grep -c -E 'y = 0' "${log_file}" || true)"
  if [[ "${y_count}" -ne 2 ]]; then
    cat "${log_file}"
    echo >&2 "${who} -difftrace expected 'y = 0' exactly 2 times (State 1 and State 4), got ${y_count}"
    return 1
  fi

  if ! awk '
    /^State 1:/ { state = 1; next }
    /^State 2:/ { state = 2; next }
    /^State 3:/ { state = 3; next }
    /^State 4:/ { state = 4; next }
    /states generated/ { state = 0 }
    /y = 0/ {
      if (state == 1) seen1 = 1
      else if (state == 2 || state == 3) bad = 1
      else if (state == 4) seen4 = 1
    }
    END {
      if (!seen1 || !seen4 || bad) exit 1
    }
  ' "${log_file}"; then
    cat "${log_file}"
    echo >&2 "${who} -difftrace failed per-state diff check (y = 0 must appear in State 1 and State 4 only)"
    return 1
  fi
}

run_tlc_difftrace() {
  local work="${root}/tlc_work"
  local meta="${root}/tlc_meta"
  local jtmp="${root}/tlc_tmp"
  local home="${root}/tlc_home"
  mkdir -p "${work}" "${meta}" "${jtmp}" "${home}/.tlaplus"
  echo NO_STATISTICS >"${home}/.tlaplus/esc.txt"
  cp "${spec_src}" "${work}/${spec_file}"
  cp "${cfg_src}" "${work}/${cfg_file}"

  local java jar
  java="$(runfile "${JAVA_BIN}")"
  jar="$(runfile "${JAR}")"

  local rc=0
  (
    cd "${work}" && exec "${java}" -XX:-UsePerfData \
      "-Djava.io.tmpdir=${jtmp}" "-Duser.home=${home}" \
      "-Dutil.ExecutionStatisticsCollector.id=NO_STATISTICS" \
      -cp "${jar}" tlc2.TLC \
      -config "${cfg_file}" -metadir "${meta}" -difftrace "${module_name}"
  ) >"${root}/tlc.log" 2>&1 || rc=$?

  if [[ "${rc}" -ne 12 ]]; then
    cat "${root}/tlc.log"
    echo >&2 "tlc -difftrace exited ${rc}, expected 12"
    return 1
  fi
  verify_difftrace_log "tlc" "${root}/tlc.log"
}

run_rust_difftrace() {
  local work="${root}/rust_work"
  mkdir -p "${work}"
  cp "${spec_src}" "${work}/${spec_file}"
  cp "${cfg_src}" "${work}/${cfg_file}"

  local rust_bin
  rust_bin="$(runfile "${RUST_BIN}")"

  local rc=0
  (
    cd "${work}" && exec "${rust_bin}" check \
      -config "${cfg_file}" -difftrace "${module_name}"
  ) >"${root}/rust.log" 2>&1 || rc=$?

  if [[ "${rc}" -ne 12 ]]; then
    cat "${root}/rust.log"
    echo >&2 "rust -difftrace exited ${rc}, expected 12"
    return 1
  fi
  verify_difftrace_log "rust" "${root}/rust.log"
}

case "${ENGINE}" in
  rust)
    run_rust_difftrace
    ;;
  tlc)
    run_tlc_difftrace
    ;;
  both)
    run_rust_difftrace
    run_tlc_difftrace
    ;;
  *)
    echo >&2 "unknown engine: ${ENGINE}"
    exit 2
    ;;
esac

echo "difftrace_test: PASS (engine=${ENGINE})"
