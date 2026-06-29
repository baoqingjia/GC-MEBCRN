#!/usr/bin/env bash
# Run demo evaluation for the shipped GC-MEBCRN checkpoint.
# Set PYTHON to choose a specific Python environment.

set -euo pipefail

cd "$(dirname "$0")/.."

GPU_ID="${1:-0}"
PYTHON_BIN="${PYTHON:-python}"
CKPT="checkpoint/gc_mebcrn_supervised_r6_radial_gd_epoch150.pth"

echo "[run_eval] python=$PYTHON_BIN GPU=$GPU_ID checkpoint=$CKPT"
echo "[run_eval] metrics -> runs_physics_guided/R6/Radial_gd/metrics.csv"

"$PYTHON_BIN" scripts/train_physics_guided.py \
  --data_dir ./dataset \
  --eval_only \
  --norm_in_json ./dataset/norm_stats_input.json \
  --norm_gt_json ./dataset/norm_stats_gt.json \
  --wf_gt_domain gt \
  --sampling_mask_test_path ./dataset/sampling_mask_test_R6_Radial_gd.npy \
  --pretrained_ckpt "$CKPT" \
  --no-save_fig \
  --gpu_id "$GPU_ID"

echo "[run_eval] done."
