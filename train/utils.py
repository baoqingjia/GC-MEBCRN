# Shared utilities for GC-MEBCRN training and evaluation.
# Includes logging, FFT helpers, checkpoint loading, metrics, and visualization.

import os
import re
import sys
import csv
import json
import numpy as np
import torch
import torch.nn as nn
import matplotlib.pyplot as plt
from os.path import join, basename, splitext
from typing import Optional


class Logger(object):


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


class NRMSELoss(nn.Module):
    def __init__(self, eps=1e-6):
        super().__init__()
        self.mse = nn.MSELoss()
        self.eps = eps

    def forward(self, x, y):
        return torch.sqrt(self.mse(x, y) + self.eps) / torch.sqrt(torch.mean(y ** 2) + self.eps)


def pack_ri_echo(x_ri: torch.Tensor) -> torch.Tensor:

    b, ch, h, w, e = x_ri.shape
    return x_ri.permute(0, 4, 1, 2, 3).contiguous().view(b, e * ch, h, w)


def ri_pack_to_complex(x_pack: torch.Tensor) -> torch.Tensor:

    b, c, h, w = x_pack.shape
    e = c // 2
    x = x_pack.view(b, e, 2, h, w).permute(0, 1, 3, 4, 2).contiguous()
    return torch.view_as_complex(x)


def complex_to_ri_pack(x_c: torch.Tensor) -> torch.Tensor:

    b, e, h, w = x_c.shape
    x_ri = torch.view_as_real(x_c).permute(0, 1, 4, 2, 3).contiguous()
    return x_ri.view(b, 2 * e, h, w)


def fft2c(x_c: torch.Tensor) -> torch.Tensor:
    k = torch.fft.ifftshift(x_c, dim=(-2, -1))
    k = torch.fft.fft2(k, norm="ortho")
    return torch.fft.fftshift(k, dim=(-2, -1))


def ifft2c(k_c: torch.Tensor) -> torch.Tensor:
    x = torch.fft.ifftshift(k_c, dim=(-2, -1))
    x = torch.fft.ifft2(x, norm="ortho")
    return torch.fft.fftshift(x, dim=(-2, -1))


@torch.no_grad()
def apply_kspace_undersampling(x_clean_pack: torch.Tensor, sampling_mask_pack: torch.Tensor):

    x_c = ri_pack_to_complex(x_clean_pack)
    k_full = fft2c(x_c)
    m = sampling_mask_pack[:, 0::2, :, :].to(k_full.real.dtype)
    k0 = k_full * m.to(k_full.dtype)
    x_zf = ifft2c(k0)
    return complex_to_ri_pack(k0), complex_to_ri_pack(x_zf)


def broadcast_sampling_mask(sampling_mask, idx, batch_size):

    if sampling_mask.ndim == 4:
        sm = np.broadcast_to(sampling_mask, (batch_size,) + sampling_mask.shape)
    elif sampling_mask.shape[0] == 1:
        sm = np.broadcast_to(sampling_mask[0], (batch_size,) + sampling_mask.shape[1:])
    else:
        sm = sampling_mask[idx]
    return np.transpose(sm, (0, 4, 2, 3, 1)).astype(np.float32)


def mask_echo_dim(mask):

    if mask.ndim == 4:
        return int(mask.shape[0])
    if mask.ndim == 5:
        return int(mask.shape[1])
    raise ValueError(f"Unsupported sampling mask dims: {mask.shape}")


def norm_stats_from_ri(ri_data, eps: float = 1e-8):


    arr = np.asarray(ri_data)
    re = arr[:, 0].astype(np.float32, copy=False).ravel()
    im = arr[:, 1].astype(np.float32, copy=False).ravel()
    return (
        (float(re.mean()), float(im.mean())),
        (float(re.std() + eps), float(im.std() + eps)),
    )


def load_norm_stats(path):

    with open(path, "r", encoding="utf-8") as f:
        p = json.load(f)
    return (
        (float(p["mean_re"]), float(p["mean_im"])),
        (float(p["std_re"]), float(p["std_im"])),
    )


def build_wf_gt_from_ri(gt_ri_np):

    gt = gt_ri_np.astype(np.float32)
    gt = np.transpose(gt, (0, 4, 1, 2, 3)).reshape(gt.shape[0], 4, gt.shape[2], gt.shape[3])
    return gt


def wf_ri_to_complex_np(wf_ri_t: torch.Tensor):

    wf = wf_ri_t.detach().cpu().numpy()
    water = wf[:, 0, ...] + 1j * wf[:, 1, ...]
    fat = wf[:, 2, ...] + 1j * wf[:, 3, ...]
    return water, fat


CSV_HEADER = [
    "Epoch", "LR",
    "Train_Loss", "Train_WF", "Train_Rec",
    "Test_Loss", "Test_WF", "Test_Rec",
    "PSNR_W", "PSNR_F", "PSNR_Avg",
    "SSIM_W", "SSIM_F", "SSIM_Avg",
    "Rec_PSNR", "Rec_SSIM",
    "Time(s)",
]


def save_metrics_to_csv(csv_path, epoch, lr, train_loss, train_wf, train_rec,
                        test_loss, test_wf, test_rec, psnr_w, psnr_f, psnr_avg,
                        ssim_w, ssim_f, ssim_avg, rec_psnr, rec_ssim, time_cost):
    file_exists = os.path.isfile(csv_path)
    with open(csv_path, mode="a", newline="") as f:
        writer = csv.writer(f)
        if not file_exists:
            writer.writerow(CSV_HEADER)
        writer.writerow([
            epoch, f"{lr:.6e}",
            f"{train_loss:.6f}", f"{train_wf:.6f}", f"{train_rec:.6f}",
            f"{test_loss:.6f}", f"{test_wf:.6f}", f"{test_rec:.6f}",
            f"{psnr_w:.6f}", f"{psnr_f:.6f}", f"{psnr_avg:.6f}",
            f"{ssim_w:.6f}", f"{ssim_f:.6f}", f"{ssim_avg:.6f}",
            f"{rec_psnr:.6f}", f"{rec_ssim:.6f}",
            f"{time_cost:.2f}",
        ])


def log_epoch(epoch, num_epoch, lr, lr_min, t, train_loss, train_wf, train_rec,
              test_loss, test_wf, test_rec, psnr_w, psnr_f, psnr_avg,
              ssim_w, ssim_f, ssim_avg, rec_psnr, rec_ssim):
    print("")
    print(f"Epoch {epoch}/{num_epoch}")
    print(f" LR: {lr:.6e} (min={lr_min:.1e}) | Time: {t:.2f}s")
    print(f" Train: Loss={train_loss:.6f} | WF={train_wf:.6f} | Rec={train_rec:.6f}")
    print(f" Test : Loss={test_loss:.6f} | WF={test_wf:.6f} | Rec={test_rec:.6f}")
    print(f" WF   PSNR(W/F/Avg): {psnr_w:.2f} / {psnr_f:.2f} / {psnr_avg:.2f}")
    print(f" WF   SSIM(W/F/Avg): {ssim_w:.4f} / {ssim_f:.4f} / {ssim_avg:.4f}")
    print(f" Rec  PSNR/SSIM    : {rec_psnr:.2f} / {rec_ssim:.4f}")
    print("****************************************", flush=True)


def infer_save_dir(mask_path: Optional[str], root: str = "./runs", suffix: str = "") -> str:

    if mask_path:
        fn = splitext(basename(mask_path))[0]
    else:
        fn = "eval_only"
    m = re.search(r"_R(\d+)_([A-Za-z]+)_([A-Za-z]+)$", fn)
    if m:
        base = join(root, f"R{m.group(1)}", f"{m.group(2)}_{m.group(3)}")
    else:
        base = join(root, fn)
    if suffix:
        base = base + "_" + suffix
    return base


def lr_at_epoch(base_lr, epoch, lr_min):
    lr = base_lr * (0.95 ** np.trunc((epoch + 1) / 5))
    return max(float(lr), float(lr_min))


def set_optimizer_lr(optimizer, lr):
    for pg in optimizer.param_groups:
        pg["lr"] = float(lr)


def _normalize_state_dict_keys(state, model_keys):
    if not state:
        return state
    if all(("base." + k) in model_keys for k in state):
        return {"base." + k: v for k, v in state.items()}
    if all(k.startswith("base.") for k in state):
        stripped = {k[len("base."):]: v for k, v in state.items()}
        if any(k in model_keys for k in stripped):
            return stripped
    return state


def _convert_ismrm_inconv_weights_to_echo_grouped(state, model_state):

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
            pieces.append(src[echo * 6:echo * 6 + 6, echo * 2:echo * 2 + 2, :, :])
        converted[key] = torch.cat(pieces, dim=0).contiguous()
        converted_keys.append(key)
    return converted, converted_keys


def _expand_wf_head_to_phys_params(state, model_state):


    converted = dict(state)
    converted_keys = []
    for key in ("separation_net.final_conv.weight", "separation_net.final_conv.bias"):
        if key not in converted or key not in model_state:
            continue
        src = converted[key]
        dst = model_state[key]
        if src.ndim != dst.ndim or src.shape[0] != 4 or dst.shape[0] != 6:
            continue
        if tuple(src.shape[1:]) != tuple(dst.shape[1:]):
            continue
        expanded = dst.detach().clone()
        expanded[:4] = src.to(dtype=expanded.dtype, device=expanded.device)
        converted[key] = expanded.contiguous()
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
    state = _normalize_state_dict_keys(state, set(model_state.keys()))
    state, converted_inconv = _convert_ismrm_inconv_weights_to_echo_grouped(state, model_state)
    state, expanded_wf_head = _expand_wf_head_to_phys_params(state, model_state)

    filtered = {}
    shape_mismatch = []
    for k, v in state.items():
        if k not in model_state:
            continue
        if tuple(v.shape) != tuple(model_state[k].shape):
            shape_mismatch.append((k, tuple(v.shape), tuple(model_state[k].shape)))
            continue
        filtered[k] = v

    if strict and (len(filtered) != len(model_state) or shape_mismatch
                   or len(filtered) != len(state)):
        raise RuntimeError("Strict pretrained loading failed due to "
                           "missing/unexpected/shape-mismatched keys.")

    missing, unexpected = model.load_state_dict(filtered, strict=False)
    print(f"Loaded pretrained checkpoint: {ckpt_path}", flush=True)
    print(f"  matched keys: {len(filtered)} / {len(model_state)}", flush=True)
    if converted_inconv:
        print(f"  converted old full inConv -> echo-grouped inConv: "
              f"{len(converted_inconv)}", flush=True)
    if expanded_wf_head:
        print(f"  expanded WF head -> physics head, copied first 4 channels: "
              f"{expanded_wf_head}", flush=True)
    if shape_mismatch:
        preview = [f"{k}: {s} -> {d}" for k, s, d in shape_mismatch[:10]]
        print(f"  shape mismatches ({len(shape_mismatch)}): {preview}", flush=True)
    if missing:
        print(f"  missing keys ({len(missing)}): {missing[:10]}", flush=True)
    if unexpected:
        print(f"  unexpected keys ({len(unexpected)}): {unexpected[:10]}", flush=True)


def parse_float_list(s, *, name):
    if s is None:
        return []
    parts = [p for p in re.split(r"[,\s]+", str(s).strip()) if p]
    try:
        return [float(p) for p in parts]
    except Exception as e:
        raise ValueError(f"Failed to parse {name}={s!r} as float list") from e


def parse_pair(s, *, name, default):
    if s is None:
        return tuple(default)
    vals = parse_float_list(s, name=name)
    if len(vals) != 2:
        raise ValueError(f"{name} must have exactly 2 floats like 're,im', got {len(vals)}")
    return (float(vals[0]), float(vals[1]))


def auto_paired_test_mask(train_mask_path):
    return train_mask_path.replace("sampling_mask_train", "sampling_mask_test")


def setup_logging(save_dir):
    os.makedirs(save_dir, exist_ok=True)
    sys.stdout = Logger(join(save_dir, "log.txt"))
    sys.stderr = sys.stdout
    print(f"Save dir: {save_dir}", flush=True)


def setup_runtime(args, seed_attr="seed", gpu_attr="gpu_id"):


    import torch.backends.cudnn as cudnn

    seed = getattr(args, seed_attr, 1234)
    gpu_id = getattr(args, gpu_attr, 0)

    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)
    if torch.cuda.is_available():
        torch.cuda.set_device(gpu_id)
        device = torch.device(f"cuda:{gpu_id}")
        print(f"Using GPU: cuda:{gpu_id}", flush=True)
    else:
        device = torch.device("cpu")
        print("Using CPU", flush=True)

    cudnn.benchmark = True
    no_tf32 = bool(getattr(args, "no_tf32", False))
    if torch.cuda.is_available():
        torch.backends.cuda.matmul.allow_tf32 = not no_tf32
        torch.backends.cudnn.allow_tf32 = not no_tf32
    print(f"Args: {args}", flush=True)
    return device


def load_sampling_masks(args):


    train_path = getattr(args, "sampling_mask_train_path", None)
    test_path = getattr(args, "sampling_mask_test_path", None)
    sm_train = None

    if train_path:
        if not os.path.exists(train_path):
            raise FileNotFoundError(f"Train sampling mask not found: {train_path}")
        sm_train = np.load(train_path, mmap_mode="r")

    if test_path:
        if not os.path.exists(test_path):
            raise FileNotFoundError(f"Test sampling mask not found: {test_path}")
        sm_test = np.load(test_path, mmap_mode="r")
    else:
        if not train_path:
            raise ValueError("A test mask is required. Pass --sampling_mask_test_path, "
                             "or pass --sampling_mask_train_path so the paired test "
                             "mask can be inferred.")
        test_path = auto_paired_test_mask(train_path)
        if not os.path.exists(test_path):
            raise FileNotFoundError(
                f"Auto paired test sampling mask not found: {test_path} "
                f"(pass --sampling_mask_test_path to set it explicitly)")
        sm_test = np.load(test_path, mmap_mode="r")

    if sm_train is not None:
        print(f"sampling_mask_train: shape={sm_train.shape}", flush=True)
    print(f"sampling_mask_test : shape={sm_test.shape}", flush=True)
    return sm_train, sm_test


def assert_echo_consistency(sm_train, sm_test, n_echo):

    if sm_train is not None and mask_echo_dim(sm_train) != n_echo:
        raise ValueError(f"sampling_mask_train echo dim != n_echo {n_echo}")
    if mask_echo_dim(sm_test) != n_echo:
        raise ValueError(f"sampling_mask_test echo dim != n_echo {n_echo}")


def save_checkpoint(model, optimizer, args, save_dir, epoch):
    if (epoch + 1) >= args.save_after_epoch and (epoch + 1) % args.save_every == 0:
        ckpt = {"epoch": epoch + 1, "model": model.state_dict(),
                "optimizer": optimizer.state_dict(), "args": vars(args)}
        name = f"GC_MEBCRN_epoch_{epoch+1}.pth"
        torch.save(ckpt, join(save_dir, name))
        print(f"Checkpoint saved: {name}", flush=True)


def build_batch(data_ri, sampling_mask, idx_batch, device, gt_ri=None):


    idx = np.array(idx_batch, dtype=np.int64)
    sm_ri = broadcast_sampling_mask(sampling_mask, idx, len(idx))
    x_clean_pack = pack_ri_echo(torch.from_numpy(data_ri[idx].astype(np.float32)).to(device))
    sm_pack = pack_ri_echo(torch.from_numpy(sm_ri).to(device))
    if gt_ri is None:
        return x_clean_pack, sm_pack
    wf_gt = torch.from_numpy(build_wf_gt_from_ri(gt_ri[idx])).to(device)
    return x_clean_pack, sm_pack, wf_gt


def ssim_like_wf_reco(pred_mag: np.ndarray, gt_mag: np.ndarray, eps: float = 1e-8) -> float:


    pred_mag = np.asarray(pred_mag)
    gt_mag = np.asarray(gt_mag)
    if gt_mag.size == 0 or pred_mag.size == 0:
        return float("nan")
    data_range = float(gt_mag.max() - gt_mag.min())
    if data_range < eps:
        data_range = 1.0
    from skimage.metrics import structural_similarity as compare_ssim


    try:
        try:
            return float(compare_ssim(pred_mag, gt_mag, channel_axis=None, data_range=data_range))
        except TypeError:
            return float(compare_ssim(pred_mag, gt_mag, multichannel=False, data_range=data_range))
    except (ValueError, RuntimeError):
        return float("nan")


def nanmean_or_nan(values) -> float:

    arr = np.asarray(values, dtype=np.float64).reshape(-1)
    if arr.size == 0:
        return float("nan")
    valid = ~np.isnan(arr)
    if not np.any(valid):
        return float("nan")
    return float(np.mean(arr[valid]))


def init_global_psnr_stats():

    return {"sse": 0.0, "count": 0, "peak": 0.0}


def update_global_psnr_stats(stats, pred_mag: np.ndarray, gt_mag: np.ndarray):


    pred_mag = np.asarray(pred_mag, dtype=np.float64)
    gt_mag = np.asarray(gt_mag, dtype=np.float64)
    if pred_mag.size == 0 or gt_mag.size == 0:
        return
    valid = np.isfinite(pred_mag) & np.isfinite(gt_mag)
    if not np.any(valid):
        return
    diff = gt_mag[valid] - pred_mag[valid]
    stats["sse"] += float(np.sum(diff * diff))
    stats["count"] += int(diff.size)
    stats["peak"] = max(float(stats["peak"]), float(np.max(np.abs(gt_mag[valid]))))


def global_psnr_from_stats(stats, eps: float = 1e-12) -> float:

    if int(stats["count"]) == 0 or float(stats["peak"]) < eps:
        return float("nan")
    mse = float(stats["sse"]) / float(stats["count"])
    if mse < eps:
        return float("inf")
    return float(10.0 * np.log10((float(stats["peak"]) ** 2) / mse))


def compute_rec_metric_values_batch(x_rec_pack, x_clean_pack, psnr_fn, ssim_fn):

    pred = ri_pack_to_complex(x_rec_pack.float()).detach().cpu().numpy()
    gt = ri_pack_to_complex(x_clean_pack.float()).detach().cpu().numpy()
    b, e, _, _ = gt.shape
    psnr_vals, ssim_vals = [], []
    for bi in range(b):
        for ei in range(e):
            pr = np.abs(pred[bi, ei]).astype(np.float32)
            g = np.abs(gt[bi, ei]).astype(np.float32)
            psnr_val = psnr_fn(pr, g)
            psnr_vals.append(psnr_val)


            if np.isnan(psnr_val):
                ssim_vals.append(float("nan"))
            else:
                ssim_vals.append(ssim_fn(pr, g))
    return np.asarray(psnr_vals, dtype=np.float64), np.asarray(ssim_vals, dtype=np.float64)


def compute_rec_metrics_batch(x_rec_pack, x_clean_pack, psnr_fn, ssim_fn):


    psnr_vals, ssim_vals = compute_rec_metric_values_batch(
        x_rec_pack, x_clean_pack, psnr_fn, ssim_fn)
    return nanmean_or_nan(psnr_vals), nanmean_or_nan(ssim_vals)


def save_image_panel(out_path, imgs, ncols, figsize=None):


    if figsize is None:
        figsize = (3 * ncols, 3)
    os.makedirs(os.path.dirname(out_path), exist_ok=True)
    fig, axes = plt.subplots(1, ncols, figsize=figsize)
    for ax, (im, title, met) in zip(axes, imgs):
        ax.imshow(im, cmap="gray")
        ax.set_title(title, fontsize=10)
        ax.axis("off")
        if met is not None:
            ax.text(0.5, 0.98, f"PSNR: {met[0]:.2f}, SSIM: {met[1]:.2f}",
                    transform=ax.transAxes, ha="center", va="top",
                    color="white", fontweight="bold", fontsize=10)
    plt.tight_layout(pad=0.2)
    fig.savefig(out_path, dpi=150, bbox_inches="tight")
    plt.close(fig)
