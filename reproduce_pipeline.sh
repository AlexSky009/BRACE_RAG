#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")"
case "${1:-}" in
  "") exec bash run_revision.sh ;;
  --rerun-slm|--full-recompute) ;;
  *) echo "Usage: bash reproduce_pipeline.sh [--rerun-slm|--full-recompute]" >&2; exit 2 ;;
esac
V=$(command -v "${PYTHON:-python3}")
"$V" -c 'import sys, platform; assert sys.version_info >= (3,12) and sys.platform=="darwin" and platform.machine()=="arm64", "Use Python >=3.12 on Apple Silicon"'
V=$("$V" -c 'import sys; print(sys.executable)')
source ./private_run.sh
new_run pipeline
E=02_BRACE_RAG_Source_Code/experiments
if [[ -f 01_Recombined_Datasets/test_1600_benchmark.jsonl ]]; then
  "$V" "$E/step1_prepare_datasets.py" --verify
else
  "$V" "$E/step1_prepare_datasets.py"
fi
if [[ $1 == --full-recompute ]]; then
  "$V" "$E/step2_extract_mps_features.py" --splits dev test stress
else
  "$V" "$E/step2_extract_mps_features.py" --meta-only --with-b7
fi
"$V" "$E/step3_calibrate_dev_params.py"
"$V" "$E/step4_run_main_and_ablations.py" --stages main ablation pareto sensitivity stress optimality --force
"$V" "$E/step5_run_cross_slm_and_prof.py" --force
"$V" -m pytest -q -rs 02_BRACE_RAG_Source_Code/tests
