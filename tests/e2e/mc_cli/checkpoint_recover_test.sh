#!/usr/bin/env bash
#
# Two-phase -checkpoint -> -recover round-trip E2E test.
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
CHKPT_MINS="1"
RUST_ONLY="false"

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
    --checkpoint=*) CHKPT_MINS="${arg#--checkpoint=}" ;;
    --rust-only) RUST_ONLY="true" ;;
    *)
      echo >&2 "checkpoint_recover_test: unknown arg: ${arg}"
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
    echo >&2 "checkpoint_recover_test: runfile not found: ${raw}"
    exit 2
  fi
  printf '%s\n' "${path}"
}

if [[ -z "${TEST_TMPDIR:-}" ]]; then
  TEST_TMPDIR="$(mktemp -d "${TMPDIR:-/tmp}/chkpt_test.XXXXXX")"
  trap 'rm -rf "${TEST_TMPDIR}"' EXIT
fi

root="${TEST_TMPDIR}/chkpt_recover"
rm -rf "${root}"
mkdir -p "${root}"

spec_src="$(runfile "${SPEC}")"
cfg_src="$(runfile "${CONFIG}")"
spec_file="${SPEC##*/}"
cfg_file="${CONFIG##*/}"
module_name="${spec_file%.tla}"

run_tlc_roundtrip() {
  local work="${root}/tlc_work"
  local meta1="${root}/tlc_meta1"
  local meta2="${root}/tlc_meta2"
  local jtmp="${root}/tlc_tmp"
  local home="${root}/tlc_home"
  mkdir -p "${work}" "${meta1}" "${meta2}" "${jtmp}" "${home}/.tlaplus"
  echo NO_STATISTICS >"${home}/.tlaplus/esc.txt"
  cp "${spec_src}" "${work}/${spec_file}"
  cp "${cfg_src}" "${work}/${cfg_file}"

  local java jar
  java="$(runfile "${JAVA_BIN}")"
  jar="$(runfile "${JAR}")"

  local rc1=0
  (
    cd "${work}" && exec "${java}" -XX:-UsePerfData \
      "-Djava.io.tmpdir=${jtmp}" "-Duser.home=${home}" \
      "-Dutil.ExecutionStatisticsCollector.id=NO_STATISTICS" \
      -cp "${jar}" tlc2.TLC \
      -config "${cfg_file}" -metadir "${meta1}" -workers 1 -checkpoint 1 "${module_name}"
  ) >"${root}/tlc_p1.log" 2>&1 || rc1=$?

  if [[ "${rc1}" -ne 12 ]]; then
    cat "${root}/tlc_p1.log"
    echo >&2 "tlc phase 1 exited ${rc1}, expected 12"
    return 1
  fi

  local chkpt_dir
  chkpt_dir="$(find "${meta1}" -name 'vars.chkpt' -exec dirname {} \; | head -n 1)"
  if [[ -z "${chkpt_dir}" || ! -d "${chkpt_dir}" ]]; then
    cat "${root}/tlc_p1.log"
    echo >&2 "tlc phase 1 did not create vars.chkpt under ${meta1}"
    return 1
  fi

  local rc2=0
  (
    cd "${work}" && exec "${java}" -XX:-UsePerfData \
      "-Djava.io.tmpdir=${jtmp}" "-Duser.home=${home}" \
      "-Dutil.ExecutionStatisticsCollector.id=NO_STATISTICS" \
      -cp "${jar}" tlc2.TLC \
      -config "${cfg_file}" -metadir "${meta2}" -workers 1 -recover "${chkpt_dir}" "${module_name}"
  ) >"${root}/tlc_p2.log" 2>&1 || rc2=$?

  if [[ "${rc2}" -ne 0 ]]; then
    cat "${root}/tlc_p2.log"
    echo >&2 "tlc phase 2 exited ${rc2}, expected 0"
    return 1
  fi
  if ! grep -q -E "Recovery completed" "${root}/tlc_p2.log"; then
    cat "${root}/tlc_p2.log"
    echo >&2 "tlc phase 2 log missing 'Recovery completed'"
    return 1
  fi
  if ! grep -q -E "Model checking completed" "${root}/tlc_p2.log"; then
    cat "${root}/tlc_p2.log"
    echo >&2 "tlc phase 2 log missing 'Model checking completed'"
    return 1
  fi
}

run_rust_roundtrip() {
  local work="${root}/rust_work"
  local meta1="${root}/rust_meta1"
  local meta2="${root}/rust_meta2"
  mkdir -p "${work}" "${meta1}" "${meta2}"
  cp "${spec_src}" "${work}/${spec_file}"
  cp "${cfg_src}" "${work}/${cfg_file}"

  local rust_bin
  rust_bin="$(runfile "${RUST_BIN}")"

  local rc1=0
  (
    cd "${work}" && exec "${rust_bin}" check \
      -config "${cfg_file}" -metadir "${meta1}" -workers 1 -checkpoint "${CHKPT_MINS}" "${module_name}"
  ) >"${root}/rust_p1.log" 2>&1 || rc1=$?

  if [[ "${rc1}" -ne 12 ]]; then
    cat "${root}/rust_p1.log"
    echo >&2 "rust phase 1 exited ${rc1}, expected 12"
    return 1
  fi

  local chkpt_dir
  chkpt_dir="$(find "${meta1}" -name 'vars.chkpt' -exec dirname {} \; | head -n 1)"
  if [[ -z "${chkpt_dir}" || ! -d "${chkpt_dir}" ]]; then
    cat "${root}/rust_p1.log"
    echo >&2 "rust phase 1 did not create vars.chkpt under ${meta1}"
    return 1
  fi

  local rc2=0
  (
    cd "${work}" && exec "${rust_bin}" check \
      -config "${cfg_file}" -metadir "${meta2}" -workers 1 -recover "${chkpt_dir}" "${module_name}"
  ) >"${root}/rust_p2.log" 2>&1 || rc2=$?

  if [[ "${rc2}" -ne 0 ]]; then
    cat "${root}/rust_p2.log"
    echo >&2 "rust phase 2 exited ${rc2}, expected 0"
    return 1
  fi
  if ! grep -q -E "Recovery completed" "${root}/rust_p2.log"; then
    cat "${root}/rust_p2.log"
    echo >&2 "rust phase 2 log missing 'Recovery completed'"
    return 1
  fi
  if ! grep -q -E "Model checking completed" "${root}/rust_p2.log"; then
    cat "${root}/rust_p2.log"
    echo >&2 "rust phase 2 log missing 'Model checking completed'"
    return 1
  fi
}

case "${ENGINE}" in
  rust)
    run_rust_roundtrip
    ;;
  tlc)
    if [[ "${RUST_ONLY}" == "true" ]]; then
      echo "checkpoint_recover_test: SKIP (engine=tlc, rust-only)"
      exit 0
    fi
    run_tlc_roundtrip
    ;;
  both)
    run_rust_roundtrip
    if [[ "${RUST_ONLY}" != "true" ]]; then
      run_tlc_roundtrip
    fi
    ;;
  *)
    echo >&2 "unknown engine: ${ENGINE}"
    exit 2
    ;;
esac

echo "checkpoint_recover_test: PASS (engine=${ENGINE})"
