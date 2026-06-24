#!/usr/bin/env python3
# -*- coding: utf-8 -*-

"""
Supervised GC_MEBCRN Training

- Data split: train / val / test loaded from ./data/{train,val,test}.npy (same split logic as WF_reco).
- Actual training uses (train + val) combined.
- All inputs are already ROI-masked in image domain -> NO ROI masking in this script.
- Metrics: full-image WF PSNR/SSIM (Water/Fat + Avg) and Rec PSNR/SSIM.
"""

import os
import sys
import time
import re
import csv
import argparse
import json
import numpy as np

import matplotlib.pyplot as plt

import torch
import torch.nn as nn
import torch.optim as optim
import torch.backends.cudnn as cudnn

from os.path import join, basename, splitext
from skimage.metrics import structural_similarity as compare_ssim
from skimage.metrics import peak_signal_noise_ratio as compare_psnr

from utils.metric import complex_psnr

try:
    from models.gc_mebcrn_ismrm_echo_group_inconv import GC_MEBCRN
except Exception:
    from gc_mebcrn_ismrm_echo_group_inconv import GC_MEBCRN

print("Using GC_MEBCRN from:", GC_MEBCRN.__module__)

# import model
#try:
#    from models.gc_mebcrn_ismrm import GC_MEBCRN
#except Exception:
#    from gc_mebcrn_ismrm import GC_MEBCRN
# -------------------------
# Logger
# -------------------------
class Logger(object):
    """Redirect stdout/stderr to both console and a log file."""
    def __init__(self, filename):
        self.terminal = sys.stdout
        self.log = open(filename, "a", encoding="utf-8")

    def write(self, message):
        self.terminal.write(message)
        self.terminal.flush()
        self.log.write(message)
        self.log.flush()

    def flush(self):
        self.terminal.flush()
        self.log.flush()


NORM_IN = None
NORM_GT = None


def _normalize_state_dict_keys_for_model(state, model_keys):
    keys = list(state.keys())
    if not keys:
        return state

    if all(("base." + k) in model_keys for k in keys):
        return {"base." + k: v for k, v in state.items()}

    if all(k.startswith("base.") for k in keys):
        stripped = {k[len("base."):]: v for k, v in state.items()}
        if any(k in model_keys for k in stripped):
            return stripped

    return state


def _convert_ismrm_inconv_weights_to_echo_grouped(state, model_state):
    """Convert old full inConv weights to echo-grouped inConv weights."""
    converted = dict(state)
    converted_keys = []

    for key, src in state.items():
        if not re.fullmatch(r"units\.\d+\.inConv\.weight", key):
            continue
        if key not in model_state:
            continue

        dst = model_state[key]
        if src.ndim != 4 or dst.ndim != 4:
            continue
        if src.shape[0] != dst.shape[0] or src.shape[2:] != dst.shape[2:]:
            continue
        if dst.shape[1] != 2:
            continue

        n_echo = dst.shape[0] // 6
        if n_echo <= 0 or src.shape[1] != 2 * n_echo:
            continue

        pieces = []
        for echo in range(n_echo):
            out0 = echo * 6
            in0 = echo * 2
            pieces.append(src[out0:out0 + 6, in0:in0 + 2, :, :])
        converted[key] = torch.cat(pieces, dim=0).contiguous()
        converted_keys.append(key)

    return converted, converted_keys


def maybe_load_pretrained_checkpoint(model, ckpt_path, strict=False):
    if not ckpt_path:
        return
    if not os.path.isfile(ckpt_path):
        raise FileNotFoundError(f"Pretrained checkpoint not found: {ckpt_path}")

    ckpt = torch.load(ckpt_path, map_location="cpu")
    if isinstance(ckpt, dict):
        if "model" in ckpt and isinstance(ckpt["model"], dict):
            state = ckpt["model"]
        elif "state_dict" in ckpt and isinstance(ckpt["state_dict"], dict):
            state = ckpt["state_dict"]
        elif "model_state_dict" in ckpt and isinstance(ckpt["model_state_dict"], dict):
            state = ckpt["model_state_dict"]
        else:
            state = ckpt
    else:
        state = ckpt

    model_state = model.state_dict()
    model_keys = set(model_state.keys())
    state = _normalize_state_dict_keys_for_model(state, model_keys)
    state, converted_inconv = _convert_ismrm_inconv_weights_to_echo_grouped(state, model_state)

    filtered_state = {}
    shape_mismatch = []
    for k, v in state.items():
        if k not in model_state:
            continue
        if tuple(v.shape) != tuple(model_state[k].shape):
            shape_mismatch.append((k, tuple(v.shape), tuple(model_state[k].shape)))
            continue
        filtered_state[k] = v

    if strict and (len(filtered_state) != len(model_state) or shape_mismatch or len(filtered_state) != len(state)):
        raise RuntimeError("Strict pretrained loading failed due to missing/unexpected/shape-mismatched keys.")

    missing, unexpected = model.load_state_dict(filtered_state, strict=False)
    print(f"Loaded pretrained checkpoint: {ckpt_path}", flush=True)
    print(f"  matched keys: {len(filtered_state)} / {len(model_state)}", flush=True)
    if converted_inconv:
        print(f"  converted old full inConv -> echo-grouped inConv: {len(converted_inconv)}", flush=True)
    if shape_mismatch:
        preview = [f"{k}: {src} -> {dst}" for k, src, dst in shape_mismatch[:10]]
        print(f"  shape mismatches ({len(shape_mismatch)}): {preview}", flush=True)
    if missing:
        print(f"  missing keys ({len(missing)}): {missing[:10]}", flush=True)
    if unexpected:
        print(f"  unexpected keys ({len(unexpected)}): {unexpected[:10]}", flush=True)


def load_norm_stats(path):
    with open(path, "r", encoding="utf-8") as f:
        payload = json.load(f)
    mean_re = float(payload["mean_re"])
    mean_im = float(payload["mean_im"])
    std_re = float(payload["std_re"])
    std_im = float(payload["std_im"])
    return (mean_re, mean_im), (std_re, std_im)

# -------------------------
# CSV helper
# -------------------------
def save_metrics_to_csv(
    csv_path, epoch, lr,
    train_loss, train_wf, train_rec,
    test_loss, test_wf, test_rec,
    psnr_w, psnr_f, psnr_avg,
    ssim_w, ssim_f, ssim_avg,
    rec_psnr, rec_ssim,
    time_cost
):
    file_exists = os.path.isfile(csv_path)
    with open(csv_path, mode="a", newline="") as f:
        writer = csv.writer(f)
        if not file_exists:
            writer.writerow([
                "Epoch", "LR",
                "Train_Loss", "Train_WF", "Train_Rec",
                "Test_Loss",  "Test_WF",  "Test_Rec",
                # Original
                "PSNR_W", "PSNR_F", "PSNR_Avg",
                "SSIM_W", "SSIM_F", "SSIM_Avg",
                "Rec_PSNR", "Rec_SSIM",
                "Time(s)"
            ])
        writer.writerow([
            epoch, f"{lr:.6e}",
            f"{train_loss:.6f}", f"{train_wf:.6f}", f"{train_rec:.6f}",
            f"{test_loss:.6f}",  f"{test_wf:.6f}",  f"{test_rec:.6f}",
            f"{psnr_w:.6f}", f"{psnr_f:.6f}", f"{psnr_avg:.6f}",
            f"{ssim_w:.6f}", f"{ssim_f:.6f}", f"{ssim_avg:.6f}",
            f"{rec_psnr:.6f}", f"{rec_ssim:.6f}",
            f"{time_cost:.2f}"
        ])

# -------------------------
# Auto save_dir naming
# -------------------------
def infer_save_dir(mask_train_path: str, root: str = "./runs", suffix: str = "") -> str:
    """
    Examples:
      sampling_mask_train_R3_Cartesian_bd.npy -> runs/R3/Cartesian_bd
      sampling_mask_train_R6_Radial_gd.npy    -> runs/R6/Radial_gd
    """
    fn = splitext(basename(mask_train_path))[0]
    m = re.search(r"_R(\d+)_([A-Za-z]+)_([A-Za-z]+)$", fn)
    if m:
        R = f"R{m.group(1)}"
        pattern = m.group(2)
        style = m.group(3)
        base = join(root, R, f"{pattern}_{style}")
    else:
        base = join(root, fn)

    if suffix:
        base = base + "_" + suffix
    return base

# -------------------------
# Loss
# -------------------------
class NRMSELoss(nn.Module):
    def __init__(self, eps=1e-6):
        super().__init__()
        self.mse = nn.MSELoss()
        self.eps = eps

    def forward(self, x, y):
        return torch.sqrt(self.mse(x, y) + self.eps) / torch.sqrt(torch.mean(y ** 2) + self.eps)

# -------------------------
# Packing helpers
# -------------------------
def pack_ri_echo(x_ri: torch.Tensor) -> torch.Tensor:
    """
    x_ri: (B,2,H,W,E) -> (B,2E,H,W)
    """
    b, two, h, w, e = x_ri.shape
    assert two == 2
    x = x_ri.permute(0, 4, 1, 2, 3).contiguous()  # (B,E,2,H,W)
    return x.view(b, 2 * e, h, w)

def ri_pack_to_complex(x_pack: torch.Tensor) -> torch.Tensor:
    """
    (B,2E,H,W) -> complex (B,E,H,W)
    """
    b, c, h, w = x_pack.shape
    e = c // 2
    x = x_pack.view(b, e, 2, h, w).permute(0, 1, 3, 4, 2).contiguous()
    return torch.view_as_complex(x)

def complex_to_ri_pack(x_c: torch.Tensor) -> torch.Tensor:
    """
    complex (B,E,H,W) -> (B,2E,H,W)
    """
    b, e, h, w = x_c.shape
    x_ri = torch.view_as_real(x_c)          # (B,E,H,W,2)
    x_ri = x_ri.permute(0, 1, 4, 2, 3).contiguous()
    return x_ri.view(b, 2 * e, h, w)


# -------------------------
# Centered FFT
# -------------------------
def fft2c(x_c: torch.Tensor) -> torch.Tensor:
    x_s = torch.fft.ifftshift(x_c, dim=(-2, -1))
    k = torch.fft.fft2(x_s, norm="ortho")
    return torch.fft.fftshift(k, dim=(-2, -1))

def ifft2c(k_c: torch.Tensor) -> torch.Tensor:
    k_s = torch.fft.ifftshift(k_c, dim=(-2, -1))
    x = torch.fft.ifft2(k_s, norm="ortho")
    return torch.fft.fftshift(x, dim=(-2, -1))

# -------------------------
# GT prep
# -------------------------
def build_wf_gt_from_ri(test_gt_ri_np):
    """
    test_gt_ri_np: (B,2,H,W,2) float (RI, WF)
    returns: (B,4,H,W)
    """
    gt = test_gt_ri_np.astype(np.float32)
    gt = np.transpose(gt, (0, 4, 1, 2, 3)).reshape(gt.shape[0], 4, gt.shape[2], gt.shape[3])
    return gt

def load_wf_gt_ri(data_dir: str, split: str, gt_source: str = "default", gt_conj: bool = False):
    if gt_source == "gc_full":
        path = join(data_dir, f"{split}_gc_GT.npy")
    elif gt_source == "default":
        path = join(data_dir, f"{split}GT.npy")
    else:
        raise ValueError(f"unknown gt_source: {gt_source}")
    if not os.path.isfile(path):
        raise FileNotFoundError(f"GT file not found: {path}")
    arr = np.load(path, mmap_mode="r")
    if gt_conj:
        arr = np.array(arr, dtype=np.float32, copy=True)
        arr[:, 1, :, :, :] *= -1.0
    return arr, path

def compute_gt_norm_stats_from_ri(gt_ri: np.ndarray, eps: float = 1e-8):
    gt = np.asarray(gt_ri, dtype=np.float32)
    re = gt[:, 0, :, :, :].reshape(-1)
    im = gt[:, 1, :, :, :].reshape(-1)
    return (
        (float(re.mean()), float(im.mean())),
        (float(re.std() + eps), float(im.std() + eps)),
    )

# -------------------------
# Sampling simulation
# -------------------------

@torch.no_grad()
def apply_kspace_undersampling(x_clean_pack: torch.Tensor, sampling_mask_pack: torch.Tensor):
    """
    Clean image -> FFT -> * sampling mask -> IFFT (ZF)
    Returns: k0_pack, x_zf_pack
    """
    x_c = ri_pack_to_complex(x_clean_pack)       # (B,E,H,W)
    k_full = fft2c(x_c)
    m = sampling_mask_pack[:, 0::2, :, :].to(k_full.real.dtype)  # (B,E,H,W)
    k0 = k_full * m.to(k_full.dtype)
    x_zf = ifft2c(k0)
    return complex_to_ri_pack(k0), complex_to_ri_pack(x_zf)

@torch.no_grad()
def scale_only_normalize(x_clean_pack, k0_pack, x_zf_pack, wf_gt, mask_pack, eps=1e-8):
    """
    Per-sample scale s from sampled k0 RMS; scale all terms to keep DC valid.
    """
    k0_c = ri_pack_to_complex(k0_pack)  # (B,E,H,W)
    m = mask_pack[:, 0::2, :, :].to(k0_c.real.dtype)
    mag2 = (k0_c.real**2 + k0_c.imag**2) * m
    num = m.sum(dim=(1, 2, 3)).clamp_min(1.0)
    den = mag2.sum(dim=(1, 2, 3))
    s = torch.sqrt(den / num + eps).view(-1, 1, 1, 1)

    x_clean_pack = x_clean_pack / s
    k0_pack      = k0_pack / s
    x_zf_pack    = x_zf_pack / s
    wf_gt        = wf_gt / s
    return x_clean_pack, k0_pack, x_zf_pack, wf_gt

@torch.no_grad()
def percentile_scale_image_domain(x_clean_pack: torch.Tensor, wf_gt: torch.Tensor, q: float = 0.95, eps: float = 1e-8):
    """
    Image-domain normalization BEFORE converting to k-space.

    Per-sample scale s = 95th percentile (q) of |x_clean| over non-zero voxels (across all echoes).
    Then divide x_clean_pack and wf_gt by s.
    """
    x_c = ri_pack_to_complex(x_clean_pack)  # (B,E,H,W)
    mag = torch.abs(x_c)                   # (B,E,H,W)

    b = mag.shape[0]
    s_list = []
    for i in range(b):
        v = mag[i].reshape(-1)
        v = v[v > eps]
        if v.numel() == 0:
            s = torch.ones((), device=x_clean_pack.device, dtype=x_clean_pack.dtype)
        else:
            s = torch.quantile(v, q).clamp_min(eps).to(dtype=x_clean_pack.dtype)
        s_list.append(s)

    s = torch.stack(s_list, dim=0).view(b, 1, 1, 1)
    x_clean_pack = x_clean_pack / s
    wf_gt = wf_gt / s
    return x_clean_pack, wf_gt

# -------------------------
# WF_reco normalization + SSIM (match WF_reco.py)
# -------------------------

@torch.no_grad()
def wf_reco_normalize_image_domain(x_clean_pack: torch.Tensor, wf_gt: torch.Tensor):
    """Match WF_reco.dataset_normalize().

    Stats copied from WF_reco.dataset_normalize:
      mean1, std1 for input RI channels
      mean2, std2 for GT RI channels

    Shapes:
      - x_clean_pack: (B, 2E, H, W)  where even idx=real, odd idx=imag
      - wf_gt:        (B, 4,  H, W)  channels [Wr, Wi, Fr, Fi]
    """
    global NORM_IN, NORM_GT
    if NORM_IN is None or NORM_GT is None:
        mean1 = (-161.1807071382206, 1361.1654357147088)
        std1  = (14395.118747473216, 14419.118940669792)
        mean2 = (-2337.518837319076, 1575.591773519404)
        std2  = (14583.30640687689, 14529.459839751646)
    else:
        mean1, std1 = NORM_IN
        mean2, std2 = NORM_GT

    # input (all echoes share the same RI stats)
    x_clean_pack[:, 0::2, :, :] = (x_clean_pack[:, 0::2, :, :] - mean1[0]) / std1[0]
    x_clean_pack[:, 1::2, :, :] = (x_clean_pack[:, 1::2, :, :] - mean1[1]) / std1[1]

    # GT: water/fat share stats by RI channel
    wf_gt[:, 0, :, :] = (wf_gt[:, 0, :, :] - mean2[0]) / std2[0]  # Wr
    wf_gt[:, 2, :, :] = (wf_gt[:, 2, :, :] - mean2[0]) / std2[0]  # Fr
    wf_gt[:, 1, :, :] = (wf_gt[:, 1, :, :] - mean2[1]) / std2[1]  # Wi
    wf_gt[:, 3, :, :] = (wf_gt[:, 3, :, :] - mean2[1]) / std2[1]  # Fi
    return x_clean_pack, wf_gt

def ssim_like_wf_reco(pred_mag: np.ndarray, gt_mag: np.ndarray, eps: float = 1e-8) -> float:
    """SSIM like WF_reco: compare_ssim(abs(pred), abs(gt), multichannel=False).

    Compatible with both:
      - old skimage: compare_ssim(..., multichannel=False)
      - new skimage: structural_similarity(..., channel_axis=None, data_range=...)
    """
    dr = float(gt_mag.max() - gt_mag.min())
    if dr < eps:
        dr = 1.0
    try:
        return float(compare_ssim(pred_mag, gt_mag, multichannel=False, data_range=dr))
    except TypeError:
        return float(compare_ssim(pred_mag, gt_mag, channel_axis=None, data_range=dr))

# -------------------------

# -------------------------
# Batch builders
# -------------------------
def build_train_batch(train_data_ri, sampling_mask_train, trainGT_ri, idx_batch, device):
    """
    Train (train+val):
      x_clean = train.npy / val.npy (already ROI-masked in image domain)
      sampling = sampling_mask_train
      wf_gt = trainGT.npy / valGT.npy (RI)
    """
    idx = np.array(idx_batch, dtype=np.int64)

    x_clean_ri = train_data_ri[idx].astype(np.float32)  # (B,2,H,W,E) already ROI-masked
    wf_gt = build_wf_gt_from_ri(trainGT_ri[idx])        # (B,4,H,W)

    x_clean_pack = pack_ri_echo(torch.from_numpy(x_clean_ri).to(device))
    wf_gt_t = torch.from_numpy(wf_gt).to(device)
    if isinstance(sampling_mask_train, dict):
        sm_pack = sampling_mask_train
    else:
        if sampling_mask_train.ndim == 4:
            sm_np = np.broadcast_to(sampling_mask_train, (len(idx),) + sampling_mask_train.shape)
        elif sampling_mask_train.shape[0] == 1:
            sm_np = np.broadcast_to(sampling_mask_train[0], (len(idx),) + sampling_mask_train.shape[1:])
        else:
            sm_np = sampling_mask_train[idx]
        sm_ri = np.transpose(sm_np, (0, 4, 2, 3, 1)).astype(np.float32)
        sm_pack = pack_ri_echo(torch.from_numpy(sm_ri).to(device))
    return x_clean_pack, sm_pack, wf_gt_t

def build_test_batch(test_data_ri, sampling_mask_test, testGT_ri, idx_batch, device):
    """
    Test:
      test.npy already ROI-masked => no ROI multiply
      sampling = sampling_mask_test
      wf_gt = testGroundtruth.npy (RI) -> reshape
    """
    idx = np.array(idx_batch, dtype=np.int64)

    x_clean_ri = test_data_ri[idx].astype(np.float32)  # (B,2,H,W,E)
    wf_gt = build_wf_gt_from_ri(testGT_ri[idx])        # (B,4,H,W)

    x_clean_pack = pack_ri_echo(torch.from_numpy(x_clean_ri).to(device))
    wf_gt_t = torch.from_numpy(wf_gt).to(device)
    if isinstance(sampling_mask_test, dict):
        sm_pack = sampling_mask_test
    else:
        if sampling_mask_test.ndim == 4:
            sm_np = np.broadcast_to(sampling_mask_test, (len(idx),) + sampling_mask_test.shape)
        elif sampling_mask_test.shape[0] == 1:
            sm_np = np.broadcast_to(sampling_mask_test[0], (len(idx),) + sampling_mask_test.shape[1:])
        else:
            sm_np = sampling_mask_test[idx]
        sm_ri = np.transpose(sm_np, (0, 4, 2, 3, 1)).astype(np.float32)
        sm_pack = pack_ri_echo(torch.from_numpy(sm_ri).to(device))
    return x_clean_pack, sm_pack, wf_gt_t

def wf_ri_to_complex_np(wf_ri_t: torch.Tensor):
    """
    wf_ri_t: (B,4,H,W) where channels are [Wr, Wi, Fr, Fi]
    returns:
      water: (B,H,W) complex64/complex128 (numpy)
      fat  : (B,H,W) complex
    """
    wf = wf_ri_t.detach().cpu().numpy()
    water = wf[:, 0, ...] + 1j * wf[:, 1, ...]
    fat   = wf[:, 2, ...] + 1j * wf[:, 3, ...]
    return water, fat

@torch.no_grad()
def compute_rec_metrics_batch(x_rec_pack: torch.Tensor, x_clean_pack: torch.Tensor, eps: float = 1e-8):
    """
    Full-image Rec metrics (same spirit as the original script):
      PSNR: complex_psnr with peak="max"
      SSIM: SSIM on magnitude
    Averaged over (B * E).
    """
    pred = ri_pack_to_complex(x_rec_pack.float()).detach().cpu().numpy()   # (B,E,H,W) complex
    gt   = ri_pack_to_complex(x_clean_pack.float()).detach().cpu().numpy() # (B,E,H,W) complex

    b, e, _, _ = gt.shape
    psnr_sum, ssim_sum, cnt = 0.0, 0.0, 0
    for bi in range(b):
        for ei in range(e):
            psnr_sum += complex_psnr(gt[bi, ei], pred[bi, ei], peak="max")

            gt_mag = np.abs(gt[bi, ei]).astype(np.float32)
            pr_mag = np.abs(pred[bi, ei]).astype(np.float32)
            ssim_sum += ssim_like_wf_reco(pr_mag, gt_mag)
            cnt += 1

    if cnt == 0:
        return 0.0, 0.0
    return psnr_sum / cnt, ssim_sum / cnt



# -------------------------
# Visualization (match WF_reco spirit, but richer panels)
# -------------------------
def _psnr_ssim_complex(gt_c: np.ndarray, pred_c: np.ndarray):
    """PSNR: complex_psnr(peak='max'); SSIM: magnitude SSIM like WF_reco."""
    psnr = float(complex_psnr(gt_c, pred_c, peak="max"))
    gt_mag = np.abs(gt_c).astype(np.float32)
    pr_mag = np.abs(pred_c).astype(np.float32)
    ssim = float(ssim_like_wf_reco(pr_mag, gt_mag))
    return psnr, ssim

@torch.no_grad()
def save_visualization_row(
    out_path: str,
    x_in_pack: torch.Tensor,
    x_rec_pack: torch.Tensor,
    x_gt_pack: torch.Tensor,
    wf_pred: torch.Tensor,
    wf_gt: torch.Tensor,
    sample_idx: int,
    echo_idx: int = 0,
):
    """Save a 1x7 panel:
    Input | Rec_aux Pred | Rec_aux GT | Water Pred | Water GT | Fat Pred | Fat GT

    For predicted/output images, overlay: "PSNR: XX.XX, SSIM: X.XX" (white, bold, top-center).
    """
    os.makedirs(os.path.dirname(out_path), exist_ok=True)

    # --- Input / Rec (pick one echo) ---
    x_in_c  = ri_pack_to_complex(x_in_pack.float())[sample_idx, echo_idx].detach().cpu().numpy()
    x_rec_c = ri_pack_to_complex(x_rec_pack.float())[sample_idx, echo_idx].detach().cpu().numpy()
    x_gt_c  = ri_pack_to_complex(x_gt_pack.float())[sample_idx, echo_idx].detach().cpu().numpy()

    in_mag  = np.abs(x_in_c).astype(np.float32)
    rec_mag = np.abs(x_rec_c).astype(np.float32)
    gt_mag  = np.abs(x_gt_c).astype(np.float32)

    rec_psnr, rec_ssim = _psnr_ssim_complex(x_gt_c, x_rec_c)

    # --- WF ---
    w_pred_b, f_pred_b = wf_ri_to_complex_np(wf_pred[sample_idx:sample_idx+1])
    w_gt_b,   f_gt_b   = wf_ri_to_complex_np(wf_gt[sample_idx:sample_idx+1])
    w_pred_c, f_pred_c = w_pred_b[0], f_pred_b[0]
    w_gt_c,   f_gt_c   = w_gt_b[0],   f_gt_b[0]

    w_pred_mag = np.abs(w_pred_c).astype(np.float32)
    w_gt_mag   = np.abs(w_gt_c).astype(np.float32)
    f_pred_mag = np.abs(f_pred_c).astype(np.float32)
    f_gt_mag   = np.abs(f_gt_c).astype(np.float32)

    w_psnr, w_ssim = _psnr_ssim_complex(w_gt_c, w_pred_c)
    f_psnr, f_ssim = _psnr_ssim_complex(f_gt_c, f_pred_c)

    imgs = [
        (in_mag,      "Input",          None),
        (rec_mag,     "Rec_aux Pred",   (rec_psnr, rec_ssim)),
        (gt_mag,      "Rec_aux GT",      None),
        (w_pred_mag,  "Water Pred",     (w_psnr, w_ssim)),
        (w_gt_mag,    "Water GT",        None),
        (f_pred_mag,  "Fat Pred",       (f_psnr, f_ssim)),
        (f_gt_mag,    "Fat GT",          None),
    ]

    fig, axes = plt.subplots(1, 7, figsize=(21, 3))
    for ax, (im, title, met) in zip(axes, imgs):
        ax.imshow(im, cmap="gray")
        ax.set_title(title, fontsize=10)
        ax.axis("off")
        if met is not None:
            psnr_v, ssim_v = met
            ax.text(
                0.5, 0.98,
                f"PSNR: {psnr_v:.2f}, SSIM: {ssim_v:.2f}",
                transform=ax.transAxes,
                ha="center", va="top",
                color="white", fontweight="bold",
                fontsize=10,
            )
    plt.tight_layout(pad=0.2)
    fig.savefig(out_path, dpi=150, bbox_inches="tight")
    plt.close(fig)

# =========================
# Main
# =========================
def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--num_epoch", type=int, default=150)
    parser.add_argument("--batch_size", type=int, default=8)
    parser.add_argument("--lr", type=float, default=1e-3)

    # LR lower bound
    parser.add_argument("--lr_min", type=float, default=2e-4,
                        help="Learning rate lower bound. Final lr = max(schedule_lr, lr_min).")

    # 1. Set the default reconstruction loss weight (lambda_rec) to 1.0.
    parser.add_argument("--lambda_rec", type=float, default=1.0)

    # 2. Add the separation loss weight (lambda_wf), defaulting to 0.1.
    parser.add_argument("--lambda_wf", type=float, default=0.1)

    # auto naming
    parser.add_argument("--run_root", type=str, default="./runs_unsupervised")
    parser.add_argument("--save_dir", type=str, default=None, help="If None, auto inferred from sampling mask filename.")
    parser.add_argument("--exp_suffix", type=str, default="", help="Optional suffix appended to auto save_dir.")
    parser.add_argument("--data_dir", type=str, default="./data",
                        help="Directory containing train/val/test and trainGT/valGT/testGT npy files.")
    parser.add_argument("--norm_in_json", type=str, default=None,
                        help="Optional JSON for input RI mean/std. Defaults to data_dir/norm_stats_input.json if present.")
    parser.add_argument("--norm_gt_json", type=str, default=None,
                        help="Optional JSON for GT RI mean/std. Defaults to data_dir/norm_stats_gt.json if present.")
    parser.add_argument("--gt_source", type=str, default="default", choices=["default", "gc_full"],
                        help="Supervised W/F target source. default uses {split}GT.npy; "
                             "gc_full uses {split}_gc_GT.npy from the current graph-cut family.")
    parser.add_argument("--gt_conj", action="store_true",
                        help="Conjugate complex W/F targets after loading.")

    # sampling masks (train path required, test path auto paired)
    parser.add_argument("--sampling_mask_train_path", type=str, required=True,
                        help="e.g. ./data/sampling_mask_train_R3_Cartesian_bd.npy")
    parser.add_argument("--no_tf32", action="store_true", default=False,
                        help="Disable TF32 matmul/cuDNN acceleration.")

    # model config
    parser.add_argument("--use_recon", action="store_true", default=True)
    parser.add_argument("--num_gc_units", type=int, default=7)
    parser.add_argument("--nc", type=int, default=10)
    parser.add_argument("--nr", type=int, default=4)
    parser.add_argument("--disable_dc", action="store_true",
                    help="Disable data consistency layers for DC ablation.")
    parser.add_argument("--disable_channel_shuffle", action="store_true",
                    help="Disable channel shuffle in DenseNet subnet for ablation.")

    # save
    parser.add_argument("--save_after_epoch", type=int, default=10)
    parser.add_argument("--save_every", type=int, default=10)

    # visualization (similar to WF_reco, but with richer panels)
    parser.add_argument("--save_fig", action="store_true", default=True,
                    help="Whether to save visualization figures.")
    parser.add_argument("--no_save_fig", action="store_true", default=False,
                        help="Disable saving visualization figures.")
    parser.add_argument("--vis_after_epoch", type=int, default=100,
                    help="Start saving visualizations after this epoch (1-based).")
    parser.add_argument("--vis_every", type=int, default=10,
                    help="Save visualizations every N epochs (1-based).")
    parser.add_argument("--vis_num", type=int, default=8,
                    help="How many test samples to visualize each time.")
    parser.add_argument("--vis_echo", type=int, default=0,
                    help="Which echo index to visualize for input/rec (0-based).")
    parser.add_argument("--n_echo", type=int, default=0,
                    help="Echo count. If 0, infer from train.npy.")
    parser.add_argument("--pretrained_ckpt", type=str, default=None,
                    help="Optional checkpoint to initialize model weights.")
    parser.add_argument("--strict_pretrained", action="store_true",
                    help="Require exact checkpoint/model key and shape match.")
    
    # gpu
    parser.add_argument("--gpu_id", type=int, default=0)
    parser.add_argument("--seed", type=int, default=1234)

    args = parser.parse_args()

    global NORM_IN, NORM_GT
    norm_in_json = args.norm_in_json if args.norm_in_json else join(args.data_dir, "norm_stats_input.json")
    norm_gt_json = args.norm_gt_json if args.norm_gt_json else (
        join(args.data_dir, "norm_stats_gt.json") if args.gt_source == "default" else None
    )
    if os.path.isfile(norm_in_json) and norm_gt_json and os.path.isfile(norm_gt_json):
        NORM_IN = load_norm_stats(norm_in_json)
        NORM_GT = load_norm_stats(norm_gt_json)
        print(f"Loaded norm stats from {norm_in_json} and {norm_gt_json}", flush=True)
    elif os.path.isfile(norm_in_json):
        NORM_IN = load_norm_stats(norm_in_json)
        print(f"Loaded input norm stats from {norm_in_json}", flush=True)
        if args.gt_source != "default" and args.norm_gt_json is None:
            print("GT norm stats will be computed from loaded GT data", flush=True)
        else:
            print("Using built-in WF_reco GT normalization stats", flush=True)
    else:
        print("Using built-in WF_reco normalization stats", flush=True)

    # auto save_dir
    if args.save_dir is None:
        args.save_dir = infer_save_dir(args.sampling_mask_train_path, args.run_root, args.exp_suffix)
    os.makedirs(args.save_dir, exist_ok=True)

    # logging
    sys.stdout = Logger(join(args.save_dir, "log.txt"))
    sys.stderr = sys.stdout
    csv_path = join(args.save_dir, "metrics.csv")
    vis_dir = join(args.save_dir, "vis")
    os.makedirs(vis_dir, exist_ok=True)

    print(f"Save dir: {args.save_dir}", flush=True)
    print(f"Args: {args}", flush=True)

    # seed
    np.random.seed(args.seed)
    torch.manual_seed(args.seed)
    torch.cuda.manual_seed_all(args.seed)

    # device
    if torch.cuda.is_available():
        torch.cuda.set_device(args.gpu_id)
        device = torch.device(f"cuda:{args.gpu_id}")
        print(f"Using GPU: cuda:{args.gpu_id}", flush=True)
    else:
        device = torch.device("cpu")
        print("Using CPU", flush=True)

    cudnn.benchmark = True
    use_tf32 = (torch.cuda.is_available() and (not bool(args.no_tf32)))
    torch.backends.cuda.matmul.allow_tf32 = bool(use_tf32)
    torch.backends.cudnn.allow_tf32 = bool(use_tf32)

    # ---- load sampling masks (train + auto paired test) ----
    if not os.path.exists(args.sampling_mask_train_path):
        raise FileNotFoundError(f"Train sampling mask not found: {args.sampling_mask_train_path}")

    sampling_mask_test_path = args.sampling_mask_train_path.replace("sampling_mask_train", "sampling_mask_test")
    if not os.path.exists(sampling_mask_test_path):
        raise FileNotFoundError(f"Auto paired test sampling mask not found: {sampling_mask_test_path}")
    sampling_mask_train = np.load(args.sampling_mask_train_path, mmap_mode="r")
    sampling_mask_test  = np.load(sampling_mask_test_path, mmap_mode="r")
    print(f"sampling_mask_train: {args.sampling_mask_train_path} shape={sampling_mask_train.shape}", flush=True)
    print(f"sampling_mask_test : {sampling_mask_test_path} shape={sampling_mask_test.shape}", flush=True)

    # ---- load datasets ----
    # train / val / test are already ROI-masked in image domain (RI)
    train_data = np.load(join(args.data_dir, "train.npy"), mmap_mode="r")  # (N,2,H,W,E)
    val_data   = np.load(join(args.data_dir, "val.npy"),   mmap_mode="r")  # (N,2,H,W,E)
    test_data  = np.load(join(args.data_dir, "test.npy"),  mmap_mode="r")  # (N,2,H,W,E)

    trainGT_ri, train_gt_path = load_wf_gt_ri(args.data_dir, "train", args.gt_source, args.gt_conj)
    valGT_ri, val_gt_path = load_wf_gt_ri(args.data_dir, "val", args.gt_source, args.gt_conj)
    testGT_ri, test_gt_path = load_wf_gt_ri(args.data_dir, "test", args.gt_source, args.gt_conj)
    print(f"GT source train: {train_gt_path}", flush=True)
    print(f"GT source val  : {val_gt_path}", flush=True)
    print(f"GT source test : {test_gt_path}", flush=True)
    if args.gt_conj:
        print("GT conjugation enabled", flush=True)

    # actual training uses train + val (consistent with WF_reco)
    n_train = int(train_data.shape[0])
    n_val   = int(val_data.shape[0])
    train_data = np.concatenate([np.asarray(train_data), np.asarray(val_data)], axis=0)
    trainGT_ri = np.concatenate([np.asarray(trainGT_ri), np.asarray(valGT_ri)], axis=0)
    del val_data, valGT_ri
    if args.gt_source != "default" and args.norm_gt_json is None:
        NORM_GT = compute_gt_norm_stats_from_ri(trainGT_ri)
        print(
            "Computed GT norm stats from loaded training GT: "
            f"mean={NORM_GT[0]} std={NORM_GT[1]}",
            flush=True,
        )

    # shape sanity
    print(f"train+val data: {train_data.shape} | train+val GT: {trainGT_ri.shape}", flush=True)
    print(f"test data     : {test_data.shape} | test GT     : {testGT_ri.shape}", flush=True)

    # indices
    train_indices = np.arange(train_data.shape[0], dtype=np.int64)
    test_indices  = np.arange(test_data.shape[0], dtype=np.int64)

    print(f"Train samples: {len(train_indices)} | Test samples: {len(test_indices)}", flush=True)

    # ---- infer echo count ----
    n_echo = int(train_data.shape[-1])
    if args.n_echo and int(args.n_echo) != n_echo:
        raise ValueError(f"n_echo mismatch: train.npy has {n_echo}, args.n_echo={args.n_echo}")
    args.n_echo = n_echo

    def _mask_echo_dim(mask: np.ndarray) -> int:
        if mask.ndim == 4:
            return int(mask.shape[0])
        if mask.ndim == 5:
            return int(mask.shape[1])
        raise ValueError(f"Unsupported sampling mask dims: {mask.shape}")

    sm_train_e = _mask_echo_dim(sampling_mask_train)
    sm_test_e = _mask_echo_dim(sampling_mask_test)
    if sm_train_e != args.n_echo:
        raise ValueError(f"sampling_mask_train echo dim {sm_train_e} != n_echo {args.n_echo}")
    if sm_test_e != args.n_echo:
        raise ValueError(f"sampling_mask_test echo dim {sm_test_e} != n_echo {args.n_echo}")

    # ---- model ----
    model = GC_MEBCRN(
        n_echo=args.n_echo,
        num_gc_units=args.num_gc_units,
        nc=args.nc,
        nr=args.nr,
        use_recon=args.use_recon,
    ).to(device)
    maybe_load_pretrained_checkpoint(model, args.pretrained_ckpt, strict=bool(args.strict_pretrained))

    criterion_wf  = NRMSELoss().to(device)
    criterion_rec = NRMSELoss().to(device)

    optimizer = optim.Adam(model.parameters(), lr=args.lr, betas=(0.9, 0.999))

    print("Start training...", flush=True)

    for epoch in range(args.num_epoch):
        t_start = time.time()

        # -----------------
        # LR schedule (match original) + lower bound clamp
        # -----------------
        lr = args.lr * (0.95 ** np.trunc((epoch + 1) / 5))
        lr = max(float(lr), float(args.lr_min))
        for pg in optimizer.param_groups:
            pg["lr"] = float(lr)

        # -----------------
        # Train
        # -----------------
        model.train()
        np.random.shuffle(train_indices)

        t_loss_acc = 0.0
        t_wf_acc = 0.0
        t_rec_acc = 0.0
        t_count = 0

        for b0 in range(0, len(train_indices), args.batch_size):
            idx_batch = train_indices[b0: min(b0 + args.batch_size, len(train_indices))]
            if len(idx_batch) == 0:
                break

            x_clean_pack, sm_pack, wf_gt = build_train_batch(
                train_data, sampling_mask_train,
                trainGT_ri, idx_batch, device
            )

            with torch.no_grad():
                x_clean_pack, wf_gt = wf_reco_normalize_image_domain(x_clean_pack, wf_gt)
                k0_pack, x_zf_pack = apply_kspace_undersampling(x_clean_pack, sm_pack)

            #x_rec, wf_pred = model(x_zf_pack, k0_pack, sm_pack)
            x_rec, out = model(x_zf_pack, k0_pack, sm_pack)
            wf_pred = out[:, :4, :, :]

            loss_wf = criterion_wf(wf_pred, wf_gt)
            loss_rec = criterion_rec(x_rec, x_clean_pack)
            loss = float(args.lambda_wf) * loss_wf + float(args.lambda_rec) * loss_rec

            optimizer.zero_grad(set_to_none=True)
            loss.backward()
            optimizer.step()

            bs = len(idx_batch)
            t_loss_acc += float(loss.detach().cpu()) * bs
            t_wf_acc   += float(loss_wf.detach().cpu()) * bs
            t_rec_acc  += float(loss_rec.detach().cpu()) * bs
            t_count    += bs

        t_denom = max(t_count, 1)
        train_loss = t_loss_acc / t_denom
        train_wf   = t_wf_acc / t_denom
        train_rec  = t_rec_acc / t_denom

        # -----------------
        # Test
        # -----------------
        model.eval()

        v_loss_acc = 0.0
        v_wf_acc = 0.0
        v_rec_acc = 0.0

        # Full-image WF metrics
        psnr_w = psnr_f = 0.0
        ssim_w = ssim_f = 0.0

        # Full-image Rec metrics
        rec_psnr_acc = rec_ssim_acc = 0.0

        v_count = 0

        with torch.no_grad():
            vis_saved = 0
            do_vis = (bool(args.save_fig) and (not bool(args.no_save_fig)) and ((epoch + 1) >= int(args.vis_after_epoch)) and (((epoch + 1) % int(args.vis_every)) == 0))
            for b0 in range(0, len(test_indices), args.batch_size):
                idx_batch = test_indices[b0: min(b0 + args.batch_size, len(test_indices))]
                if len(idx_batch) == 0:
                    break

                x_clean_pack, sm_pack, wf_gt = build_test_batch(
                    test_data, sampling_mask_test, testGT_ri, idx_batch, device
                )

                x_clean_pack, wf_gt = wf_reco_normalize_image_domain(x_clean_pack, wf_gt)
                k0_pack, x_zf_pack = apply_kspace_undersampling(x_clean_pack, sm_pack)

                #x_rec, wf_pred = model(x_zf_pack, k0_pack, sm_pack)
                x_rec, out = model(x_zf_pack, k0_pack, sm_pack)
                wf_pred = out[:, :4, :, :]

                loss_wf = criterion_wf(wf_pred, wf_gt)
                loss_rec = criterion_rec(x_rec, x_clean_pack)
                loss = float(args.lambda_wf) * loss_wf + float(args.lambda_rec) * loss_rec

                if do_vis and (vis_saved < int(args.vis_num)):
                    for si in range(len(idx_batch)):
                        if vis_saved >= int(args.vis_num):
                            break
                        out_png = join(vis_dir, f"epoch_{epoch+1:04d}_sample_{vis_saved:03d}.png")
                        save_visualization_row(
                            out_png,
                            x_in_pack=x_zf_pack,
                            x_rec_pack=x_rec,
                            x_gt_pack=x_clean_pack,
                            wf_pred=wf_pred,
                            wf_gt=wf_gt,
                            sample_idx=si,
                            echo_idx=int(args.vis_echo),
                        )
                        vis_saved += 1

                bs = len(idx_batch)
                v_loss_acc += float(loss.detach().cpu()) * bs
                v_wf_acc   += float(loss_wf.detach().cpu()) * bs
                v_rec_acc  += float(loss_rec.detach().cpu()) * bs

                w_pred, f_pred = wf_ri_to_complex_np(wf_pred)
                w_gt, f_gt = wf_ri_to_complex_np(wf_gt)
                for i in range(bs):
                    psnr_w += complex_psnr(w_gt[i], w_pred[i], peak="max")
                    psnr_f += complex_psnr(f_gt[i], f_pred[i], peak="max")
                    wgt = np.abs(w_gt[i]).astype(np.float32)
                    wpr = np.abs(w_pred[i]).astype(np.float32)
                    fgt = np.abs(f_gt[i]).astype(np.float32)
                    fpr = np.abs(f_pred[i]).astype(np.float32)

                    ssim_w += ssim_like_wf_reco(wpr, wgt)
                    ssim_f += ssim_like_wf_reco(fpr, fgt)

                rp, rs = compute_rec_metrics_batch(x_rec, x_clean_pack)
                rec_psnr_acc += rp * bs
                rec_ssim_acc += rs * bs
                v_count += bs

        v_denom = max(v_count, 1)
        test_loss = v_loss_acc / v_denom
        test_wf   = v_wf_acc / v_denom
        test_rec  = v_rec_acc / v_denom

        # Full WF averages
        psnr_w /= v_denom
        psnr_f /= v_denom
        ssim_w /= v_denom
        ssim_f /= v_denom
        psnr_avg = 0.5 * (psnr_w + psnr_f)
        ssim_avg = 0.5 * (ssim_w + ssim_f)

        # Full Rec averages
        rec_psnr = rec_psnr_acc / v_denom
        rec_ssim = rec_ssim_acc / v_denom

        t_end = time.time()
        epoch_time = t_end - t_start

        print("")
        print(f"Epoch {epoch+1}/{args.num_epoch}")
        print(f" LR: {lr:.6e} (min={args.lr_min:.1e}) | Time: {epoch_time:.2f}s")
        print(f" Train: Loss={train_loss:.6f} | WF={train_wf:.6f} | Rec={train_rec:.6f}")
        print(f" Test : Loss={test_loss:.6f} | WF={test_wf:.6f} | Rec={test_rec:.6f}")

        print(f" WF   PSNR(W/F/Avg): {psnr_w:.2f} / {psnr_f:.2f} / {psnr_avg:.2f}")
        print(f" WF   SSIM(W/F/Avg): {ssim_w:.4f} / {ssim_f:.4f} / {ssim_avg:.4f}")
        print(f" Rec  PSNR/SSIM    : {rec_psnr:.2f} / {rec_ssim:.4f}")

        print("****************************************", flush=True)

        save_metrics_to_csv(
            csv_path, epoch + 1, lr,
            train_loss, train_wf, train_rec,
            test_loss, test_wf, test_rec,
            psnr_w, psnr_f, psnr_avg,
            ssim_w, ssim_f, ssim_avg,
            rec_psnr, rec_ssim,
            epoch_time
        )

        # checkpoint
        late = (epoch + 1) >= args.save_after_epoch
        interval = ((epoch + 1) % args.save_every == 0)
        if late and interval:
            ckpt = {
                "epoch": epoch + 1,
                "model": model.state_dict(),
                "optimizer": optimizer.state_dict(),
                "args": vars(args),
            }
            ckpt_name = f"GC_MEBCRN_epoch_{epoch+1}.pth"
            torch.save(ckpt, join(args.save_dir, ckpt_name))
            print(f"Checkpoint saved: {ckpt_name}", flush=True)

if __name__ == "__main__":
    main()
