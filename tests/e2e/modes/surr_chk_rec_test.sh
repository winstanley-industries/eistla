#!/usr/bin/env bash
#
# Two-phase -checkpoint 0 -> -recover round-trip E2E test for UTF-16 surrogates (HIR + AOT).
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

SKIP_REASON=""
SPEC=""
BASE_CFG=""
LIVE_CFG=""
RUST_BIN=""
AOT_BIN=""

while (( $# > 0 )); do
  arg="$1"
  shift
  case "${arg}" in
    --skip-reason=*) SKIP_REASON="${arg#--skip-reason=}" ;;
    --spec=*) SPEC="${arg#--spec=}" ;;
    --base-config=*) BASE_CFG="${arg#--base-config=}" ;;
    --live-config=*) LIVE_CFG="${arg#--live-config=}" ;;
    --rust-bin=*) RUST_BIN="${arg#--rust-bin=}" ;;
    --aot-bin=*) AOT_BIN="${arg#--aot-bin=}" ;;
    *)
      echo >&2 "surr_chk_rec_test: unknown arg: ${arg}"
      exit 2
      ;;
  esac
done

if [[ -n "${SKIP_REASON}" ]]; then
  echo "surr_chk_rec_test: SKIP (${SKIP_REASON})"
  exit 0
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
    echo >&2 "surr_chk_rec_test: runfile not found: ${raw}"
    exit 2
  fi
  printf '%s\n' "${path}"
}

if [[ -z "${TEST_TMPDIR:-}" ]]; then
  TEST_TMPDIR="$(mktemp -d "${TMPDIR:-/tmp}/surr_chk_rec.XXXXXX")"
  trap 'rm -rf "${TEST_TMPDIR}"' EXIT
fi

root="${TEST_TMPDIR}/surr_chk_rec"
rm -rf "${root}"
mkdir -p "${root}"

spec_src="$(runfile "${SPEC}")"
base_cfg_src="$(runfile "${BASE_CFG}")"
live_cfg_src="$(runfile "${LIVE_CFG}")"
rust_bin="$(runfile "${RUST_BIN}")"
aot_bin="$(runfile "${AOT_BIN}")"
spec_file="${SPEC##*/}"
base_cfg_file="${BASE_CFG##*/}"
live_cfg_file="${LIVE_CFG##*/}"
module_name="${spec_file%.tla}"

run_roundtrip() {
  local mode="$1"
  local bin="$2"
  local work="${root}/${mode}_work"
  local meta1="${root}/${mode}_meta1"
  local meta2="${root}/${mode}_meta2"
  mkdir -p "${work}" "${meta1}" "${meta2}"
  cp "${spec_src}" "${work}/${spec_file}"
  cp "${base_cfg_src}" "${work}/${base_cfg_file}"
  cp "${live_cfg_src}" "${work}/${live_cfg_file}"

  local rc1=0
  if [[ "${mode}" == "hir" ]]; then
    (
      cd "${work}" && exec "${bin}" check \
        -workers 1 -deadlock -checkpoint 0 -metadir "${meta1}" \
        -config "${base_cfg_file}" "${module_name}"
    ) >"${root}/${mode}_p1.log" 2>&1 || rc1=$?
  else
    (
      cd "${work}" && exec "${bin}" \
        -workers 1 -deadlock -checkpoint 0 -metadir "${meta1}" \
        -config "${base_cfg_file}" "${module_name}"
    ) >"${root}/${mode}_p1.log" 2>&1 || rc1=$?
  fi
  if [[ "${rc1}" -ne 0 ]]; then
    cat "${root}/${mode}_p1.log"
    echo >&2 "${mode} phase 1 exited ${rc1}, expected 0"
    return 1
  fi

  local chkpt_dir
  chkpt_dir="$(find "${meta1}" -name 'vars.chkpt' -exec dirname {} \; | head -n 1)"
  if [[ -z "${chkpt_dir}" || ! -d "${chkpt_dir}" ]]; then
    cat "${root}/${mode}_p1.log"
    echo >&2 "${mode} phase 1 did not create vars.chkpt under ${meta1}"
    return 1
  fi

  local rc2=0
  if [[ "${mode}" == "hir" ]]; then
    (
      cd "${work}" && exec "${bin}" check \
        -workers 1 -deadlock -recover "${chkpt_dir}" -metadir "${meta2}" \
        -config "${live_cfg_file}" "${module_name}"
    ) >"${root}/${mode}_p2.log" 2>&1 || rc2=$?
  else
    (
      cd "${work}" && exec "${bin}" \
        -workers 1 -deadlock -recover "${chkpt_dir}" -metadir "${meta2}" \
        -config "${live_cfg_file}" "${module_name}"
    ) >"${root}/${mode}_p2.log" 2>&1 || rc2=$?
  fi
  if [[ "${rc2}" -ne 0 ]]; then
    cat "${root}/${mode}_p2.log"
    echo >&2 "${mode} phase 2 exited ${rc2}, expected 0"
    return 1
  fi
  if ! grep -q -E "Recovery completed" "${root}/${mode}_p2.log"; then
    cat "${root}/${mode}_p2.log"
    echo >&2 "${mode} phase 2 log missing 'Recovery completed'"
    return 1
  fi
  if ! grep -q -E "Model checking completed" "${root}/${mode}_p2.log"; then
    cat "${root}/${mode}_p2.log"
    echo >&2 "${mode} phase 2 log missing 'Model checking completed'"
    return 1
  fi
}

run_roundtrip "hir" "${rust_bin}"
run_roundtrip "aot" "${aot_bin}"
echo "surr_chk_rec_test: PASS"
