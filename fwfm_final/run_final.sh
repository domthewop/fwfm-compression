#!/usr/bin/env bash
set -euo pipefail
if [[ $# != 4 ]]; then echo 'Usage: bash run_final.sh avazu|criteo DATA PREVIOUS_CONFIRM_DIR OUTPUT_DIR' >&2; exit 2; fi
HERE=$(cd -- "$(dirname -- "$0")" && pwd)
FMT=$1; DATA=$(realpath "$2"); PREV=$(realpath "$3"); OUT=$(realpath -m "$4")
mkdir -p "$OUT"
export OPENBLAS_NUM_THREADS=4 OMP_NUM_THREADS=4 MKL_NUM_THREADS=4
nvidia-smi > "$OUT/followup_gpu_info.txt"; python -m pip freeze > "$OUT/followup_environment.txt"
BASE=(--data "$DATA" --format "$FMT" --device cuda --ranks 1 2 --cal-sizes 1000 10000 --steps 1500)
# Load matching teacher checkpoints.
python -u "$HERE/final.py" "${BASE[@]}" --teacher-dir "$PREV" --out "$OUT/ridge" 2>&1 | tee "$OUT/ridge_d8.log"
# Embedding dimension sweep with fixed training settings.
for D in 8 16 32; do
  python -u "$HERE/final.py" "${BASE[@]}" --dim "$D" --lr .0005 --wd .01 --epochs 30 --patience 5 --seeds 41 42 43 --no-ridge --out "$OUT/sensitivity/d$D" 2>&1 | tee "$OUT/sensitivity_d$D.log"
done
printf '\nResults: %s\n' "$OUT"
