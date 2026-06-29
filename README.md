# GC-MEBCRN

This repository contains training and inference code for GC-MEBCRN, an
echo-consistent accelerated water-fat imaging framework with echo-wise group
convolution and physics-guided adaptation.

GC-MEBCRN first reconstructs complex multi-echo GRE images with cascaded
group-convolution and k-space data-consistency blocks, then estimates water and
fat images with a multi-echo bidirectional residual separation network.

## Project Layout

```text
GC-MEBCRN/
├── models/
│   ├── gc_mebcrn.py          # GC-DC reconstruction backbone + WF heads
│   └── bcr_rcan.py           # multi-echo BCR_RCAN separation network
├── train/
│   ├── supervised.py         # paired-reference training and evaluation
│   ├── physics_guided.py     # physics-guided training / adaptation / eval-only path
│   ├── utils.py              # FFT, RI packing, data loading, metrics, logging
│   └── metrics.py            # PSNR helper
├── scripts/
│   ├── train_supervised.py     # supervised CLI entry point
│   ├── train_physics_guided.py # physics-guided CLI entry point
│   ├── run_eval.sh             # one-line: reproduce the README water/fat metrics
│   └── run_train_supervised.sh # one-line: supervised training (needs full data)
├── dataset/
│   ├── test.npy
│   ├── testGT.npy
│   ├── sampling_mask_test_R6_Radial_gd.npy
│   ├── norm_stats_input.json
│   └── norm_stats_gt.json
├── checkpoint/
│   └── gc_mebcrn_supervised_r6_radial_gd_epoch150.pth
│                             # shipped supervised checkpoint for reproducing metrics
├── runs_supervised/
│   └── /                     # supervised outputs
└── runs_physics_guided/
    └── /                     # physics-guided outputs
```

## Data Preparation

Place the multi-echo water-fat data in `dataset/`. By default the scripts read
from `./dataset`.

```text
dataset/
├── train.npy                  # (N, 2, H, W, E), complex RI multi-echo input
├── val.npy                    # (N, 2, H, W, E)
├── test.npy                   # (N, 2, H, W, E)
├── trainGT.npy                # (N, 2, H, W, 2), water/fat RI target
├── valGT.npy                  # (N, 2, H, W, 2)
├── testGT.npy                 # (N, 2, H, W, 2)
├── sampling_mask_train_*.npy
├── sampling_mask_test_*.npy
├── norm_stats_input.json      # optional normalization override
└── norm_stats_gt.json         # optional normalization override
```

Training expects:

- `train.npy`, `val.npy`, `test.npy`.
- Matching `trainGT.npy`, `valGT.npy`, `testGT.npy`.
- A training sampling mask, for example
  `sampling_mask_train_R6_Radial_gd.npy`.
- A paired test sampling mask. If `--sampling_mask_test_path` is omitted, the
  training script infers it by replacing `sampling_mask_train` with
  `sampling_mask_test`.

Testing / eval-only expects:

- `test.npy`.
- `testGT.npy`.
- A test sampling mask, for example `sampling_mask_test_R6_Radial_gd.npy`.
- Optional `norm_stats_input.json` to reproduce the training-time input
  normalization.

If `--gt_source gc_full` is used, the target files are expected as
`train_gc_GT.npy`, `val_gc_GT.npy`, and `test_gc_GT.npy`.

## Environment

Core dependencies:

```text
torch
numpy
matplotlib
scikit-image
```

Install dependencies in your Python environment:

```bash
pip install -r requirements.txt
```

## Training

One-liner (wraps the common options below; pass an optional GPU id):

```bash
bash scripts/run_train_supervised.sh 0
# or: PYTHON=/path/to/python bash scripts/run_train_supervised.sh 0
```

> Training needs the full multi-echo split (`train.npy`, `val.npy`, `*GT.npy`,
> and a training sampling mask) under `./dataset`. The shipped repo carries
> only the demo test split, so provide the training data first.

Run paired-reference supervised training:

```bash
python scripts/train_supervised.py \
  --data_dir ./dataset \
  --sampling_mask_train_path ./dataset/sampling_mask_train_R6_Radial_gd.npy \
  --gpu_id 0
```

Common supervised options:

```bash
python scripts/train_supervised.py \
  --data_dir ./dataset \
  --sampling_mask_train_path ./dataset/sampling_mask_train_R6_Radial_gd.npy \
  --norm_in_json ./dataset/norm_stats_input.json \
  --norm_gt_json ./dataset/norm_stats_gt.json \
  --num_epoch 150 \
  --batch_size 8 \
  --lr 0.001 \
  --lr_min 0.0002 \
  --num_gc_units 7 \
  --gpu_id 0
```

Run physics-guided fine-tuning from a pretrained checkpoint:

```bash
python scripts/train_physics_guided.py \
  --data_dir ./dataset \
  --sampling_mask_train_path ./dataset/sampling_mask_train_R6_Radial_gd.npy \
  --pretrained_ckpt ./checkpoint/gc_mebcrn_supervised_r6_radial_gd_epoch150.pth \
  --num_epoch 170 \
  --batch_size 4 \
  --lr 0.0001 \
  --gpu_id 0
```

Important arguments:

- `--data_dir`: dataset directory.
- `--sampling_mask_train_path`: training sampling mask path.
- `--sampling_mask_test_path`: optional explicit test mask path.
- `--pretrained_ckpt`: optional checkpoint for warm start or fine-tuning.
- `--norm_in_json`, `--norm_gt_json`: optional normalization statistics.
- `--use_recon` / `--no-use_recon`: enable or disable the GC-DC reconstruction
  backbone.
- `--num_gc_units`: number of GC-DC cascades.
- `--gpu_id`: GPU index used when CUDA is available.

Training outputs:

```text
runs_supervised/
└── R6/
    └── Radial_gd/
        ├── metrics.csv
        ├── log.txt
        ├── GC_MEBCRN_epoch_*.pth
        └── vis/

runs_physics_guided/
└── R6/
    └── Radial_gd/
        ├── metrics.csv
        ├── log.txt
        ├── GC_MEBCRN_epoch_*.pth
        └── vis/
```

## Testing

Run a test-only smoke pass on the shipped test split:

```bash
python scripts/train_physics_guided.py \
  --data_dir ./dataset \
  --eval_only \
  --norm_in_json ./dataset/norm_stats_input.json \
  --sampling_mask_test_path ./dataset/sampling_mask_test_R6_Radial_gd.npy \
  --gpu_id 0
```

If no train/validation data are available and `--norm_in_json` is not provided,
eval-only falls back to statistics computed from `test.npy`. For exact
reproduction of a training run, pass the same normalization JSON used during
training.

To evaluate water/fat metrics with the shipped supervised checkpoint,
use the one-line wrapper (it runs the exact command below):

```bash
bash scripts/run_eval.sh 0          # optional GPU id as the first argument
# or: PYTHON=/path/to/python bash scripts/run_eval.sh 0
```

This evaluates the physics head in the GT-normalized metric domain:

```bash
python scripts/train_physics_guided.py \
  --data_dir ./dataset \
  --eval_only \
  --norm_in_json ./dataset/norm_stats_input.json \
  --norm_gt_json ./dataset/norm_stats_gt.json \
  --wf_gt_domain gt \
  --sampling_mask_test_path ./dataset/sampling_mask_test_R6_Radial_gd.npy \
  --pretrained_ckpt ./checkpoint/gc_mebcrn_supervised_r6_radial_gd_epoch150.pth \
  --no-save_fig \
  --gpu_id 0
```

Testing outputs:

```text
runs_physics_guided/
└── R6/
    └── Radial_gd/
        ├── metrics.csv
        ├── log.txt
        └── vis/
```

## Notes

- Input arrays use real/imaginary packing. Multi-echo inputs have shape
  `(N, 2, H, W, E)`.
- Water/fat targets use shape `(N, 2, H, W, 2)`, where the final dimension is
  water/fat and the second dimension is real/imaginary.
- Normalization statistics are computed from train+validation at runtime unless
  `--norm_in_json` / `--norm_gt_json` are provided.
- Large local files are ignored by Git, including `*.pth`, full training data,
  run folders, Python caches, logs, and the local manuscript document.
- When a 4-channel supervised checkpoint is loaded into the 6-channel
  physics-guided head, the first four water/fat output channels are copied and
  the extra B0/R2* channels keep their random initialization.
- To create a clean source archive, prefer `git archive` after committing the
  intended files instead of zipping the raw working directory.

## References

1. Liu K, Li X, Li Z, et al. Robust water-fat separation based on deep learning
   model exploring multi-echo nature of mGRE. Magn Reson Med.
   2021;85:2828-2841.
2. Zhang X, Zhou X, Lin M, Sun J. ShuffleNet: An extremely efficient
   convolutional neural network for mobile devices. CVPR. 2018:6848-6856.
3. Yaman B, Hosseini SAH, Moeller S, Ugurbil K, Akcakaya M. Self-supervised
   learning of physics-guided reconstruction neural networks without fully
   sampled reference data. Magn Reson Med. 2020;84:3172-3191.
