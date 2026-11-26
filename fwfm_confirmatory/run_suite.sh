#!/usr/bin/env bash
set -euo pipefail
if [[ $# != 3 ]]; then echo 'Usage: bash run_suite.sh avazu|criteo INPUT OUTDIR' >&2; exit 2; fi
HERE=$(cd -- "$(dirname -- "$0")" && pwd)
FORMAT=$1
DATA=$(realpath "$2")
OUT=$(realpath -m "$3")
mkdir -p "$OUT"
export OPENBLAS_NUM_THREADS=4 OMP_NUM_THREADS=4 MKL_NUM_THREADS=4
nvidia-smi > "$OUT/gpu_info.txt"
python -m pip freeze > "$OUT/environment.txt"
MANIFEST="${DATA%.*}.sample.json"
if [[ -f "$MANIFEST" ]]; then cp "$MANIFEST" "$OUT/data_sample.json"; fi
python -u "$HERE/confirm.py" --format "$FORMAT" --data "$DATA" --rows 2000000 --out "$OUT" --device cuda --train-dplr --nuclear --kl-distill --latency 2>&1 | tee "$OUT/run.log"
printf '\nResults: %s\n' "$OUT"
