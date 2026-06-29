#!/usr/bin/env bash
# Run supervised GC-MEBCRN training with the common options.
# Set PYTHON to choose a specific Python environment.

set -euo pipefail

cd "$(dirname "$0")/.."

GPU_ID="${1:-0}"
PYTHON_BIN="${PYTHON:-python}"
TRAIN_MASK="dataset/sampling_mask_train_R6_Radial_gd.npy"

echo "[run_train_supervised] python=$PYTHON_BIN GPU=$GPU_ID data_dir=./dataset mask=$TRAIN_MASK"
"$PYTHON_BIN" scripts/train_supervised.py \
  --data_dir ./dataset \
  --sampling_mask_train_path "$TRAIN_MASK" \
  --norm_in_json ./dataset/norm_stats_input.json \
  --norm_gt_json ./dataset/norm_stats_gt.json \
  --num_epoch 150 \
  --batch_size 8 \
  --lr 0.001 \
  --lr_min 0.0002 \
  --num_gc_units 7 \
  --gpu_id "$GPU_ID"

echo "[run_train_supervised] done. Outputs: runs_supervised/R6/Radial_gd/"
