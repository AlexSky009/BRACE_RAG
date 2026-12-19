#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")"
V=$(command -v "${PYTHON:-python3}")
"$V" -c 'import sys; sys.exit(0 if sys.version_info >= (3,12) and __debug__ else "Python >=3.12 with assertions enabled required")'
V=$("$V" -c 'import sys; print(sys.executable)')
source ./private_run.sh
export PYTHONPATH="$PWD/02_BRACE_RAG_Source_Code"
export MPLCONFIGDIR="$PWD/.plotcache"

case "${1:-}" in
  ""|--decode) ;;
  *) echo 'Usage: bash run_revision.sh [--decode]' >&2; exit 2 ;;
esac

CXX_BIN="${CXX:-}"
if [[ -z "$CXX_BIN" ]]; then
  for cand in clang++ g++ c++; do
    if command -v "$cand" >/dev/null 2>&1; then
      CXX_BIN="$cand"
      break
    fi
  done
fi
if [[ -z "$CXX_BIN" ]]; then
  echo "ERROR: A C++17 compiler (clang++ or g++) is required to compile exact.cpp." >&2
  exit 1
fi

compile_exact() {
  if [[ "$(uname -s)" == "Darwin" ]]; then
    "$CXX_BIN" -std=c++17 -O3 -dynamiclib exact.cpp -o libexact.dylib
  else
    "$CXX_BIN" -std=c++17 -O3 -shared -fPIC exact.cpp -o libexact.so
  fi
}

check_sha256() {
  local sumfile="$1"
  if command -v shasum >/dev/null 2>&1; then
    shasum -a 256 -c "$sumfile"
  elif command -v sha256sum >/dev/null 2>&1; then
    sha256sum -c "$sumfile"
  else
    "$V" - "$sumfile" <<'PY'
import hashlib, pathlib, sys
for line in pathlib.Path(sys.argv[1]).read_text().splitlines():
    if not line.strip():
        continue
    exp, rel = line.split(None, 1)
    rel = rel.lstrip("*")
    got = hashlib.sha256(pathlib.Path(rel).read_bytes()).hexdigest()
    assert got == exp, f"SHA-256 mismatch for {rel}: {got} != {exp}"
print(f"Verified {sys.argv[1]}")
PY
  fi
}

if [[ "${1:-}" == "--decode" ]]; then
  "$V" -c 'import platform,sys; assert sys.platform=="darwin" and platform.machine()=="arm64", "Apple Silicon required"'
  new_run decode
  "$V" 02_BRACE_RAG_Source_Code/experiments/step1_prepare_datasets.py --verify
  "$V" 02_BRACE_RAG_Source_Code/experiments/step2_extract_mps_features.py --meta-only
  compile_exact
  "$V" development.py
  "$V" audit.py
  "$V" -u replay.py
  "$V" -u timing_probe.py
  "$V" -u stress.py
  "$V" -u controls.py
  "$V" validate_decode.py
  "$V" -m pytest -q -rs 02_BRACE_RAG_Source_Code/tests
  echo "Fresh outputs verified in $PWD"
  exit 0
fi

root=$PWD
work=$(mktemp -d)
trap 'rm -rf "$work" "$root/libexact.dylib" "$root/libexact.so" "$root/.plotcache"' EXIT
compile_exact
check_sha256 verification/SHA256SUMS
"$V" -m pytest -q -rs 02_BRACE_RAG_Source_Code/tests
# Only published numerical inputs can participate, even after a previous local run.
mkdir "$work/verification"
cp verification/{profile.jsonl,per_question_metrics.csv} "$work/verification/"
ln -s "$root/supplement" "$work/supplement"
ln -s "$root/figure_sources" "$work/figure_sources"
(
  cd "$work"
  "$V" "$root/diagnostics.py" >/dev/null
  "$V" "$root/analysis.py" >/dev/null
  cmp verification/diagnostics.json "$root/verification/diagnostics.json"
  cmp verification/stats.json "$root/verification/stats.json"
  "$V" figure_sources/check_inputs.py .
)
(
  cd supplement
  check_sha256 SHA256SUMS
  "$V" analyse.py scores.csv | cmp - summary.json
  "$V" sensitivity.py scores.csv groups.csv | cmp - sensitivity.json
  "$V" analyse_retrieval.py retrieval.csv scores.csv groups.csv | cmp - retrieval.json
  "$V" compare.py | cmp - comparisons.json
  "$V" paired.py
)
echo "Archived metrics, diagnostics, supplement summaries and figure inputs verified."
echo "Replay counts compare F1 and token length only. extensions.json verified by checksum only."
if [[ -f 01_Recombined_Datasets/test_1600_benchmark.jsonl ]]; then
  "$V" 02_BRACE_RAG_Source_Code/experiments/step1_prepare_datasets.py --verify
  cp -R 02_BRACE_RAG_Source_Code "$work/"
  mkdir -p "$work/03_Experimental_Outputs/feature_shards"
  cp 03_Experimental_Outputs/feature_shards/*.npz "$work/03_Experimental_Outputs/feature_shards/"
  cp -R 03_Experimental_Outputs/logs "$work/03_Experimental_Outputs/"
  cp verification/stress_check.jsonl "$work/verification/"
  ln -s "$root/01_Recombined_Datasets" "$work/01_Recombined_Datasets"
  (
    cd "$work"
    export PYTHONPATH="$work/02_BRACE_RAG_Source_Code"
    "$V" 02_BRACE_RAG_Source_Code/experiments/step2_extract_mps_features.py --meta-only
    "$V" "$root/development.py"
    cmp verification/dev_proxy.json "$root/verification/dev_proxy.json"
    "$V" "$root/audit.py"
    "$V" "$root/stress_check.py"
    cmp verification/stress_check.jsonl "$root/verification/stress_check.jsonl"
  )
fi
