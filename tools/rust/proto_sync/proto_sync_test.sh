#!/usr/bin/env bash
#
# Verifies that the checked-in Cargo/Bazel protobuf bindings in
# crates/cluster/src/generated/eistla_cluster.rs stay in sync with the
# rust_prost_library output from crates/cluster/cluster.proto.
#
# Must stay compatible with bash 3.2, the /bin/bash that ships with macOS.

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

bazel_gen="$(rlocation "${TEST_WORKSPACE}/tools/rust/proto_sync/cluster_proto.lib.rs" || true)"
cargo_gen="$(rlocation "${TEST_WORKSPACE}/crates/cluster/src/generated/eistla_cluster.rs" || true)"

if [[ -z "${bazel_gen}" || ! -f "${bazel_gen}" ]]; then
  echo >&2 "ERROR: missing Bazel generated proto source in runfiles"
  exit 2
fi
if [[ -z "${cargo_gen}" || ! -f "${cargo_gen}" ]]; then
  echo >&2 "ERROR: missing checked-in generated proto source in runfiles"
  exit 2
fi

python3 - "${bazel_gen}" "${cargo_gen}" <<'PY'
import pathlib, sys

MULTI_PUNCTS = ("::", "->", "=>")
SINGLE_PUNCTS = set("{}()[],;:.<>#!=&|*+/?~^-")

def scan_raw_string(src, start):
    # start points at `r`, optional prefix `b`/`c` already skipped or passed in
    pos = start + 1
    hashes = 0
    while pos < len(src) and src[pos] == "#":
        hashes += 1
        pos += 1
    if pos >= len(src) or src[pos] != '"':
        return None
    pos += 1
    closing = '"' + ("#" * hashes)
    end = src.find(closing, pos)
    return (len(src) if end == -1 else end + len(closing))

def scan_quoted_string(src, start):
    # start points at opening '"'
    pos = start + 1
    while pos < len(src):
        if src[pos] == "\\" and pos + 1 < len(src):
            pos += 2
        elif src[pos] == '"':
            return pos + 1
        else:
            pos += 1
    return pos

def scan_char_literal(src, start):
    # Distinguish char literals ('a', '"', '\'', '\x7f', '\u{1234}') from lifetimes ('a, 'static).
    pos = start + 1
    if pos >= len(src):
        return None
    if src[pos] == "\\":
        pos += 1
        while pos < len(src) and src[pos] not in ("'", "\n"):
            pos += 1
        return pos + 1 if pos < len(src) and src[pos] == "'" else None
    if src[pos] != "'" and src[pos] != "\n" and pos + 1 < len(src) and src[pos + 1] == "'":
        return pos + 2
    return None

def tokenize_rust(src):
    tokens = []
    i = 0
    n = len(src)
    while i < n:
        ch = src[i]
        if ch.isspace():
            i += 1
            continue
        if src.startswith("//", i):
            nl = src.find("\n", i + 2)
            i = n if nl == -1 else nl + 1
            continue
        if src.startswith("/*", i):
            depth = 1
            i += 2
            while i < n and depth > 0:
                if src.startswith("/*", i):
                    depth += 1
                    i += 2
                elif src.startswith("*/", i):
                    depth -= 1
                    i += 2
                else:
                    i += 1
            continue
        if ch in ("b", "c") and i + 1 < n and src[i + 1] == "r":
            end = scan_raw_string(src, i + 1)
            if end is not None:
                tokens.append(src[i:end])
                i = end
                continue
        if ch == "r":
            end = scan_raw_string(src, i)
            if end is not None:
                tokens.append(src[i:end])
                i = end
                continue
        if ch in ("b", "c") and i + 1 < n and src[i + 1] == '"':
            end = scan_quoted_string(src, i + 1)
            tokens.append(src[i:end])
            i = end
            continue
        if ch == '"':
            end = scan_quoted_string(src, i)
            tokens.append(src[i:end])
            i = end
            continue
        if ch == "b" and i + 1 < n and src[i + 1] == "'":
            end = scan_char_literal(src, i + 1)
            if end is not None:
                tokens.append(src[i:end])
                i = end
                continue
        if ch == "'":
            end = scan_char_literal(src, i)
            if end is not None:
                tokens.append(src[i:end])
                i = end
                continue
        if ch.isalpha() or ch == "_":
            j = i + 1
            while j < n and (src[j].isalnum() or src[j] == "_"):
                j += 1
            tokens.append(src[i:j])
            i = j
            continue
        if ch.isdigit():
            j = i + 1
            while j < n and src[j].isdigit():
                j += 1
            tokens.append(src[i:j])
            i = j
            continue
        matched_multi = False
        for mp in MULTI_PUNCTS:
            if src.startswith(mp, i):
                tokens.append(mp)
                i += len(mp)
                matched_multi = True
                break
        if matched_multi:
            continue
        tokens.append(ch)
        i += 1
    # Strip trailing commas before closing delimiters or `{` (where-clause wraps)
    # because rustfmt differs on trailing commas between 8-space nested Bazel
    # output and top-level checked-in code.
    out = []
    for idx, tok in enumerate(tokens):
        if tok == "," and idx + 1 < len(tokens) and tokens[idx + 1] in (")", "]", "}", ">", "{"):
            continue
        out.append(tok)
    return out

bazel_tokens = tokenize_rust(pathlib.Path(sys.argv[1]).read_text())
prefix = ["pub", "mod", "eistla", "{", "pub", "mod", "cluster", "{"]
if bazel_tokens[:len(prefix)] != prefix or bazel_tokens[-2:] != ["}", "}"]:
    sys.stderr.write("Unexpected wrapper structure in cluster_proto.lib.rs\n")
    sys.exit(2)

expected = bazel_tokens[len(prefix):-2]
actual = tokenize_rust(pathlib.Path(sys.argv[2]).read_text())

if expected != actual:
    sys.stderr.write(
        "ERROR: crates/cluster/src/generated/eistla_cluster.rs is out of sync with crates/cluster/cluster.proto.\n"
        "Regenerate it from bazel-bin/tools/rust/proto_sync/cluster_proto.lib.rs and run rustfmt.\n"
    )
    sys.exit(1)
print("PASS: eistla_cluster.rs matches Bazel cluster_rs_proto")
PY
