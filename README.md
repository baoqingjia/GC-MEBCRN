# GC-MEBCRN

This folder is a curated copy for GC-MEBCRN supervised training.

## Python Dependencies

Install the runtime dependencies in your training environment:

```text
numpy
matplotlib
torch
scikit-image
```

## Included Code

The training entry is:

```bash
train_gc_mebcrn_supervised.py
```

Its local code dependencies are included in this folder:

```text
models/gc_mebcrn_ismrm_echo_group_inconv.py
net_pytorch/model_MEBC_GC.py
utils/metric.py
```

## Data

Full training data is intentionally not included for GitHub.

The repository includes the default normalization JSON files at the project root:

```text
norm_stats_input.json
norm_stats_gt.json
```

It also includes the first 5 samples from the default test split copied from the original BCRRCAN data directory:

```text
dataset/
  test.npy
  testGT.npy
```

By default, `train_gc_mebcrn_supervised.py` expects a `data/` directory at runtime:

```text
data/
  train.npy
  val.npy
  test.npy
  trainGT.npy
  valGT.npy
  testGT.npy
  norm_stats_input.json
  norm_stats_gt.json
  sampling_mask_train_*.npy
  sampling_mask_test_*.npy
```

If `--gt_source gc_full` is used, the script expects these GT files instead:

```text
data/
  train_gc_GT.npy
  val_gc_GT.npy
  test_gc_GT.npy
```

The paired test mask is inferred automatically by replacing `sampling_mask_train` with `sampling_mask_test` in the train mask path.

Example:

```bash
python train_gc_mebcrn_supervised.py \
  --data_dir ./data \
  --sampling_mask_train_path ./data/sampling_mask_train_R6_Radial_gd.npy
```

If the normalization JSON files are stored somewhere else, pass them explicitly:

```bash
python train_gc_mebcrn_supervised.py \
  --data_dir ./data \
  --norm_in_json ./norm_stats_input.json \
  --norm_gt_json ./norm_stats_gt.json \
  --sampling_mask_train_path ./data/sampling_mask_train_R6_Radial_gd.npy
```
