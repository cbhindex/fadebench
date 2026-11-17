#!/usr/bin/env bash
# Registration-compensated, tissue-masked Delta-E00 for every condition against the
# paired desres reference (analysis/delta_e_batch.py).
#
# Needs output/analysis/registration_residual/residual_shift.csv
# (python analysis/registration_residual.py). Writes
# output/analysis/delta_e_registered/delta_e_<condition>.csv, one row per hold-out ROI.
# desres is translated into the Original frame by the ROI's residual shift, both
# images are low-passed with sigma 2 px, and the support is the shifted reference
# tissue inside the valid overlap. tissue_fraction is the unshifted reference value.
# Needs OpenCV (cv2). PY selects the interpreter (default: python of the active
# environment); FADEBENCH_DATA_ROOT is the data root holding roi/.
set -euo pipefail
PY=${PY:-python}
WORKERS=${WORKERS:-12}
export OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 NUMEXPR_NUM_THREADS=1
cd "$(dirname "$0")/.."
DATA_ROOT=${FADEBENCH_DATA_ROOT:-data}
ROI=$DATA_ROOT/roi
OUT=output/analysis/delta_e_registered
SHIFT=output/analysis/registration_residual/residual_shift.csv
SPLIT=train_val_test_split/train_val_test_split.csv
[ -d "$ROI/roi_3000_desres" ] || { echo "No reference ROI folder $ROI/roi_3000_desres: set FADEBENCH_DATA_ROOT. Nothing written." >&2; exit 1; }
mkdir -p "$OUT"
LOG="$OUT/run.log"
echo "=== RUN START $(date -Is) pid=$$ ===" | tee -a "$LOG"
"$PY" analysis/delta_e_batch.py \
  --roi_root "$ROI" --out_dir "$OUT" --shift_csv "$SHIFT" --split_csv "$SPLIT" \
  --methods original reinhard macenko vahadane pix2pix stainnet \
  --workers "$WORKERS" --blur_sigma 2 --mask_beta 0.15 >> "$LOG" 2>&1 || rc=$?
echo "[$(date -Is)] END rc=${rc:-0}" | tee -a "$LOG"
[ "${rc:-0}" -eq 0 ] || exit "$rc"
echo "=== RUN COMPLETE $(date -Is) ===" | tee -a "$LOG"
