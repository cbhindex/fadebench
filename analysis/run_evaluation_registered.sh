#!/usr/bin/env bash
# Registration-compensated CellViT output agreement (Figure 4).
#
# Needs output/analysis/registration_residual/residual_shift.csv
# (python analysis/registration_residual.py) and metadata/common_eligible_rois.csv
# (python analysis/roi_eligibility.py --bootstrap on a first build). For every method in
# original reinhard macenko vahadane pix2pix stainnet, evaluation.py compares the
# method's CellViT nuclei with the paired desres reference after translating the
# reference contours into the Original frame by the ROI's residual shift and
# cutting both sides to the overlap. Writes
# output/evaluation_registered/evaluation_<method>_ROI_level.csv.
# evaluation.py needs OpenCV (cv2). PY selects the interpreter (default: python of the
# active environment); FADEBENCH_DATA_ROOT is the data root holding cellvit_outputs/.
set -euo pipefail
export OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 NUMEXPR_NUM_THREADS=1
cd "$(dirname "$0")/.."
PY=${PY:-python}
DATA_ROOT=${FADEBENCH_DATA_ROOT:-data}
CELLVIT=$DATA_ROOT/cellvit_outputs
OUT=output/evaluation_registered
SHIFT=output/analysis/registration_residual/residual_shift.csv
WORKERS=${WORKERS:-12}
[ -d "$CELLVIT/desres" ] || { echo "No CellViT reference folder $CELLVIT/desres: set FADEBENCH_DATA_ROOT. Nothing written." >&2; exit 1; }
mkdir -p "$OUT"
LOG="$OUT/run.log"
echo "=== RUN START $(date -Is) pid=$$ ===" | tee -a "$LOG"
for m in original reinhard macenko vahadane pix2pix stainnet; do
  echo "[$(date -Is)] START $m" | tee -a "$LOG"
  "$PY" evaluation.py --gt_dir "$CELLVIT/desres" --pred_dir "$CELLVIT/$m" \
    --out_csv "$OUT/evaluation_${m}_ROI_level.csv" \
    --roi_manifest metadata/common_eligible_rois.csv --tile_size 3000 \
    --workers "$WORKERS" --shift_csv "$SHIFT" >> "$LOG" 2>&1 || rc=$?
  echo "[$(date -Is)] END   $m rc=${rc:-0}" | tee -a "$LOG"
  [ "${rc:-0}" -eq 0 ] || exit "$rc"
done
echo "=== RUN COMPLETE $(date -Is) ===" | tee -a "$LOG"
