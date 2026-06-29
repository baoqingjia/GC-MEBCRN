# Physics-guided GC-MEBCRN training and adaptation.
# Uses k-space consistency with a chemical-shift encoding forward model.

import os
import time
import argparse
from os.path import join

import numpy as np
import torch
import torch.nn as nn
import torch.optim as optim

from models.gc_mebcrn import GC_MEBCRN_PhysicsGuided
from train.metrics import complex_psnr
from train.utils import (
    NRMSELoss, ri_pack_to_complex, complex_to_ri_pack,
    fft2c, apply_kspace_undersampling,
    load_norm_stats, norm_stats_from_ri, build_wf_gt_from_ri, wf_ri_to_complex_np,
    save_metrics_to_csv, log_epoch, infer_save_dir, lr_at_epoch,
    set_optimizer_lr, maybe_load_pretrained_checkpoint, parse_float_list,
    mask_echo_dim, setup_logging, setup_runtime,
    load_sampling_masks, assert_echo_consistency, save_checkpoint,
    build_batch, compute_rec_metric_values_batch, nanmean_or_nan,
    init_global_psnr_stats, update_global_psnr_stats, global_psnr_from_stats,
    save_image_panel, ssim_like_wf_reco,
)


NORM_IN = None
NORM_GT = None


def run(args):

    global NORM_IN, NORM_GT
    mask_path_for_dir = args.sampling_mask_train_path or args.sampling_mask_test_path
    save_dir = infer_save_dir(mask_path_for_dir, args.run_root, args.exp_suffix) \
        if args.save_dir is None else args.save_dir
    args.save_dir = save_dir
    setup_logging(save_dir)
    device = setup_runtime(args)


    if args.eval_only:
        test, testGT_ri = load_test_only(args)
        train_data, n_train = None, 0
    else:
        test, testGT_ri, train_data, n_train = load_datasets(args)
    sampling_mask_train, sampling_mask_test = load_sampling_masks(args)
    n_echo = int(test.shape[-1])
    assert_echo_consistency(sampling_mask_train, sampling_mask_test, n_echo)

    te_list = resolve_te_list(args, n_echo)


    roi_train, roi_val, roi_test = load_roi_masks(args)


    if args.norm_in_json and os.path.isfile(args.norm_in_json):
        NORM_IN = load_norm_stats(args.norm_in_json)
        print(f"Loaded input norm stats from {args.norm_in_json}", flush=True)
    elif train_data is not None:
        NORM_IN = norm_stats_from_ri(train_data)
        print("Computed input norm stats from train+val data", flush=True)
    else:


        NORM_IN = norm_stats_from_ri(test)
        print("WARNING: eval_only without train data or --norm_in_json; using test "
              "stats for input normalization (pass --norm_in_json for exact stats).",
              flush=True)
    if args.wf_gt_domain == "input":
        NORM_GT = NORM_IN
        print("WF GT metrics use INPUT norm stats --wf_gt_domain=input", flush=True)
    elif args.norm_gt_json and os.path.isfile(args.norm_gt_json):
        NORM_GT = load_norm_stats(args.norm_gt_json)
        print(f"Loaded GT norm stats from {args.norm_gt_json} (wf_gt_domain=gt)", flush=True)
    else:
        NORM_GT = norm_stats_from_ri(testGT_ri)
        print("Computed GT norm stats from test GT data (wf_gt_domain=gt)", flush=True)
    print(f"Norm stats:", flush=True)
    print(f"  input mean={NORM_IN[0]} std={NORM_IN[1]}", flush=True)
    print(f"  gt    mean={NORM_GT[0]} std={NORM_GT[1]}", flush=True)


    model = GC_MEBCRN_PhysicsGuided(
        n_echo=n_echo, num_gc_units=args.num_gc_units,
        nc=args.nc, nr=args.nr, use_recon=args.use_recon,
    ).to(device)
    maybe_load_pretrained_checkpoint(model, args.pretrained_ckpt, strict=bool(args.strict_pretrained))
    criterion_k = UTDLossKspace(n_echo=n_echo, b0=args.b0, te_list=te_list).to(device)
    criterion_rec = NRMSELoss().to(device)
    optimizer = optim.Adam(model.parameters(), lr=args.lr, betas=(0.9, 0.999))

    test_indices = np.arange(test.shape[0], dtype=np.int64)
    if train_data is not None:
        train_indices = np.arange(train_data.shape[0], dtype=np.int64)
        print(f"Train samples: {len(train_indices)} | Test samples: {len(test_indices)}", flush=True)
        print("Start training...", flush=True)
    else:
        print(f"Test samples: {len(test_indices)} (eval_only)", flush=True)

    csv_path, vis_dir = join(save_dir, "metrics.csv"), join(save_dir, "vis")
    os.makedirs(vis_dir, exist_ok=True)
    best_vis = {"psnr": -float("inf"), "ssim": -float("inf")}

    if args.eval_only:
        _run_eval(model, args, 0, 0.0, test, sampling_mask_test, test_indices, testGT_ri,
                  device, criterion_k, criterion_rec, csv_path,
                  roi_test, n_train, roi_train, roi_val, vis_dir, best_vis,
                  train_metrics=None, t0=None)
        print("[OK] eval_only finished.", flush=True)
        return

    for epoch in range(args.num_epoch):
        t0 = time.time()
        lr = lr_at_epoch(args.lr, epoch, args.lr_min)
        set_optimizer_lr(optimizer, lr)


        train_loss, train_wf, train_rec = train_one_epoch(
            model, args, train_indices, train_data, sampling_mask_train,
            device, criterion_k, criterion_rec, optimizer, n_train,
            roi_train, roi_val)


        best_vis = _run_eval(model, args, epoch + 1, lr, test, sampling_mask_test,
                            test_indices, testGT_ri, device, criterion_k, criterion_rec,
                            csv_path, roi_test, n_train, roi_train, roi_val, vis_dir, best_vis,
                            train_metrics=(train_loss, train_wf, train_rec), t0=t0)
        save_checkpoint(model, optimizer, args, save_dir, epoch)


def train_one_epoch(model, args, train_indices, train_data, sampling_mask_train,
                    device, criterion_k, criterion_rec, optimizer, n_train,
                    roi_train, roi_val):
    model.train()
    np.random.shuffle(train_indices)
    t_loss = t_wf = t_rec = 0.0
    t_count = 0

    for b0 in range(0, len(train_indices), args.batch_size):
        idx = train_indices[b0:b0 + args.batch_size]
        if len(idx) == 0:
            break
        x_clean_pack, sm_pack = build_batch(train_data, sampling_mask_train, idx, device)
        x_clean_pack = normalize_input_only(x_clean_pack)
        k0_pack, x_zf_pack = apply_kspace_undersampling(x_clean_pack, sm_pack)

        optimizer.zero_grad(set_to_none=True)
        x_rec, params = model(x_zf_pack, k0_pack, sm_pack)
        params = mask_params_batch(params, idx, n_train, roi_train, roi_val, device)

        loss = float(args.lambda_wf) * criterion_k(params, k0_pack, sm_pack) \
             + float(args.lambda_rec) * criterion_rec(x_rec, x_clean_pack)
        loss.backward()
        optimizer.step()

        bs = len(idx)
        t_loss += float(loss.detach()) * bs
        t_wf += float(criterion_k(params, k0_pack, sm_pack).detach()) * bs
        t_rec += float(criterion_rec(x_rec, x_clean_pack).detach()) * bs
        t_count += bs

    denom = max(t_count, 1)
    return t_loss / denom, t_wf / denom, t_rec / denom


def _run_eval(model, args, epoch, lr, test, sampling_mask_test, test_indices, testGT_ri,
              device, criterion_k, criterion_rec, csv_path,
              roi_test, n_train, roi_train, roi_val, vis_dir, best_vis,
              train_metrics=None, t0=None):

    model.eval()
    v_loss = v_wf = v_rec = 0.0


    psnr_w_stats = init_global_psnr_stats()
    psnr_f_stats = init_global_psnr_stats()
    psnr_all_stats = init_global_psnr_stats()
    ssim_w_l, ssim_f_l = [], []


    rec_psnr_l, rec_ssim_l = [], []
    v_count = 0

    do_vis_time = (args.save_fig and epoch >= args.vis_after_epoch
                   and epoch % args.vis_every == 0)
    vis_cache = []

    with torch.no_grad():
        for b0 in range(0, len(test_indices), args.batch_size):
            idx = test_indices[b0:b0 + args.batch_size]
            if len(idx) == 0:
                break
            x_clean_pack, sm_pack = build_batch(test, sampling_mask_test, idx, device)
            x_clean_pack = normalize_input_only(x_clean_pack)
            k0_pack, x_zf_pack = apply_kspace_undersampling(x_clean_pack, sm_pack)
            x_rec, params = model(x_zf_pack, k0_pack, sm_pack)
            params_for_metric = params

            roi2d_batch = None
            if roi_test is not None:
                roi2d_batch = np.stack(
                    [roi_raw_to_2d_mask(roi_test[int(i)], params.shape[-2], params.shape[-1])
                     for i in idx], axis=0).astype(np.float32)
                params = mask_params_with(params, roi2d_batch, device)

            loss = float(args.lambda_wf) * criterion_k(params, k0_pack, sm_pack) \
                 + float(args.lambda_rec) * criterion_rec(x_rec, x_clean_pack)
            bs = len(idx)
            v_loss += loss * bs
            v_wf += float(criterion_k(params, k0_pack, sm_pack).detach()) * bs
            v_rec += float(criterion_rec(x_rec, x_clean_pack).detach()) * bs

            rp, rs = compute_rec_metric_values_batch(
                x_rec, x_clean_pack, psnr_raw, ssim_like_wf_reco)
            rec_psnr_l.append(rp)
            rec_ssim_l.append(rs)

            wps, wss, fps, fss, w_stats, f_stats, all_stats = wf_metrics_batch(
                params_for_metric[:, 0:4], testGT_ri, idx, device, roi2d_batch)
            _merge_global_psnr_stats(psnr_w_stats, w_stats)
            _merge_global_psnr_stats(psnr_f_stats, f_stats)
            _merge_global_psnr_stats(psnr_all_stats, all_stats)
            ssim_w_l.append(wss); ssim_f_l.append(fss)

            if do_vis_time and len(vis_cache) < args.vis_num:
                wf_gt_batch = normalize_wf_gt_ri(build_wf_gt_from_ri(testGT_ri[idx]), device)
                for si in range(len(idx)):
                    if len(vis_cache) >= args.vis_num:
                        break
                    vis_cache.append({
                        "x_in_pack": x_zf_pack[si:si+1].cpu(),
                        "x_rec_pack": x_rec[si:si+1].cpu(),
                        "x_gt_pack": x_clean_pack[si:si+1].cpu(),
                        "params": params[si:si+1].cpu(),
                        "wf_gt_norm_ri": wf_gt_batch[si:si+1].cpu(),
                        "roi_mask": (roi_test[int(idx[si])] if roi_test is not None else None),
                    })
            v_count += bs

    denom = max(v_count, 1)
    test_loss, test_wf, test_rec = v_loss / denom, v_wf / denom, v_rec / denom
    def _concat_metric_chunks(chunks):
        if not chunks:
            return np.asarray([], dtype=np.float64)
        flat = [np.asarray(x, dtype=np.float64).reshape(-1) for x in chunks
                if np.asarray(x).size > 0]
        return np.concatenate(flat) if flat else np.asarray([], dtype=np.float64)

    ssim_w_arr = _concat_metric_chunks(ssim_w_l)
    ssim_f_arr = _concat_metric_chunks(ssim_f_l)
    psnr_w = global_psnr_from_stats(psnr_w_stats)
    psnr_f = global_psnr_from_stats(psnr_f_stats)
    psnr_avg = global_psnr_from_stats(psnr_all_stats)
    ssim_w = nanmean_or_nan(ssim_w_arr)
    ssim_f = nanmean_or_nan(ssim_f_arr)
    ssim_avg = nanmean_or_nan([ssim_w, ssim_f])

    rec_psnr = nanmean_or_nan(_concat_metric_chunks(rec_psnr_l))
    rec_ssim = nanmean_or_nan(_concat_metric_chunks(rec_ssim_l))

    if do_vis_time and psnr_avg > best_vis["psnr"] and ssim_avg > best_vis["ssim"]:
        for vi, item in enumerate(vis_cache):
            save_visualization_row_unsuper(
                join(vis_dir, f"epoch_{epoch:04d}_sample_{vi:03d}.png"),
                item["x_in_pack"], item["x_rec_pack"], item["x_gt_pack"], item["params"],
                wf_gt_norm=item["wf_gt_norm_ri"], roi_mask=item["roi_mask"],
                sample_idx=0, echo_idx=args.vis_echo)
        best_vis = {"psnr": psnr_avg, "ssim": ssim_avg}

    train_loss = train_wf = train_rec = 0.0
    if train_metrics is not None:
        train_loss, train_wf, train_rec = train_metrics
    elapsed = (time.time() - t0) if t0 is not None else 0.0
    log_epoch(epoch, args.num_epoch, lr, args.lr_min, elapsed,
              train_loss, train_wf, train_rec, test_loss, test_wf, test_rec,
              psnr_w, psnr_f, psnr_avg, ssim_w, ssim_f, ssim_avg, rec_psnr, rec_ssim)
    save_metrics_to_csv(csv_path, epoch, lr,
                        train_loss, train_wf, train_rec, test_loss, test_wf, test_rec,
                        psnr_w, psnr_f, psnr_avg, ssim_w, ssim_f, ssim_avg,
                        rec_psnr, rec_ssim, elapsed)
    return best_vis


def mask_params_batch(params, idx, n_train, roi_train, roi_val, device):

    if roi_train is None and roi_val is None:
        return params
    H, W = int(params.shape[-2]), int(params.shape[-1])
    roi2d = np.stack([
        roi_raw_to_2d_mask(
            roi_train[int(i)] if int(i) < n_train else
            (roi_val[int(i) - n_train] if roi_val is not None else None), H, W)
        for i in idx], axis=0).astype(np.float32)
    return mask_params_with(params, roi2d, device)


def mask_params_with(params, roi2d, device):
    return params * torch.from_numpy(roi2d).to(device=device, dtype=params.dtype).unsqueeze(1)


def _merge_global_psnr_stats(dst, src):
    dst["sse"] += float(src["sse"])
    dst["count"] += int(src["count"])
    dst["peak"] = max(float(dst["peak"]), float(src["peak"]))


def wf_metrics_batch(wf_pred, testGT_ri, idx, device, roi2d_batch):


    wf_gt_norm = normalize_wf_gt_ri(build_wf_gt_from_ri(testGT_ri[np.array(idx, dtype=np.int64)]), device)
    w_pred, f_pred = wf_ri_to_complex_np(wf_pred)
    w_gt, f_gt = wf_ri_to_complex_np(wf_gt_norm)
    wps, wss, fps, fss = [], [], [], []
    w_stats = init_global_psnr_stats()
    f_stats = init_global_psnr_stats()
    all_stats = init_global_psnr_stats()
    for i in range(len(idx)):
        wpr = np.abs(w_pred[i]).astype(np.float32)
        wgt = np.abs(w_gt[i]).astype(np.float32)
        fpr = np.abs(f_pred[i]).astype(np.float32)
        fgt = np.abs(f_gt[i]).astype(np.float32)
        update_global_psnr_stats(w_stats, wpr, wgt)
        update_global_psnr_stats(f_stats, fpr, fgt)
        update_global_psnr_stats(all_stats, wpr, wgt)
        update_global_psnr_stats(all_stats, fpr, fgt)
        w_ps = psnr_raw(wpr, wgt)
        f_ps = psnr_raw(fpr, fgt)
        wps.append(w_ps)
        fps.append(f_ps)
        wss.append(np.nan if np.isnan(w_ps) else ssim_like_wf_reco(wpr, wgt))
        fss.append(np.nan if np.isnan(f_ps) else ssim_like_wf_reco(fpr, fgt))
    return (np.asarray(wps, dtype=np.float64), np.asarray(wss, dtype=np.float64),
            np.asarray(fps, dtype=np.float64), np.asarray(fss, dtype=np.float64),
            w_stats, f_stats, all_stats)


def parse_args(argv=None):
    p = argparse.ArgumentParser(description="Physics-guided GC-MEBCRN training/adaptation.")
    p.add_argument("--num_epoch", type=int, default=170)
    p.add_argument("--batch_size", type=int, default=4)
    p.add_argument("--lr", type=float, default=1e-4)
    p.add_argument("--lr_min", type=float, default=0.0)
    p.add_argument("--lambda_rec", type=float, default=0.0)
    p.add_argument("--lambda_wf", type=float, default=1.0)

    p.add_argument("--run_root", type=str, default="./runs_physics_guided")
    p.add_argument("--save_dir", type=str, default=None)
    p.add_argument("--exp_suffix", type=str, default="")

    p.add_argument("--sampling_mask_train_path", type=str, default=None)
    p.add_argument("--sampling_mask_test_path", type=str, default=None,
                   help="Optional explicit test mask. Required for eval_only when "
                        "no train mask is available.")
    p.add_argument("--data_dir", type=str, default="./dataset")
    p.add_argument("--norm_in_json", type=str, default=None,
                   help="Optional input RI mean/std JSON. If absent, stats are computed "
                        "from train+val at runtime.")
    p.add_argument("--norm_gt_json", type=str, default=None,
                   help="Optional GT RI mean/std JSON (used only with --wf_gt_domain gt).")

    p.add_argument("--wf_gt_domain", type=str, default="input", choices=["input", "gt"],
                   help="Domain used to evaluate WF metrics: 'input' (input norm stats, "
                        "matches the k-space physics loss scale) or 'gt' (GT norm stats).")
    p.add_argument("--pretrained_ckpt", type=str, default=None)
    p.add_argument("--strict_pretrained", action="store_true")
    p.add_argument("--eval_only", action="store_true", default=False)


    p.add_argument("--b0", type=float, default=3.0)
    p.add_argument("--te_list", type=str, default=None)
    p.add_argument("--te_list_npy", type=str, default=None)


    p.add_argument("--use_recon", action=argparse.BooleanOptionalAction, default=True)
    p.add_argument("--num_gc_units", type=int, default=7)
    p.add_argument("--nc", type=int, default=10)
    p.add_argument("--nr", type=int, default=4)

    p.add_argument("--save_after_epoch", type=int, default=120)
    p.add_argument("--save_every", type=int, default=10)

    p.add_argument("--save_fig", action=argparse.BooleanOptionalAction, default=True)
    p.add_argument("--vis_after_epoch", type=int, default=0)
    p.add_argument("--vis_every", type=int, default=10)
    p.add_argument("--vis_num", type=int, default=8)
    p.add_argument("--vis_echo", type=int, default=0)

    p.add_argument("--gpu_id", type=int, default=0)
    p.add_argument("--seed", type=int, default=1234)
    args = p.parse_args(argv)
    if args.vis_every <= 0:
        p.error("--vis_every must be > 0")
    if args.save_every <= 0:
        p.error("--save_every must be > 0")
    if args.eval_only:
        if not args.sampling_mask_test_path and not args.sampling_mask_train_path:
            p.error("--eval_only requires --sampling_mask_test_path, or "
                    "--sampling_mask_train_path to infer the paired test mask")
    elif not args.sampling_mask_train_path:
        p.error("training requires --sampling_mask_train_path")
    return args


def load_datasets(args):


    train_raw = np.load(join(args.data_dir, "train.npy"), mmap_mode="r")
    val = np.load(join(args.data_dir, "val.npy"), mmap_mode="r")
    test = np.load(join(args.data_dir, "test.npy"), mmap_mode="r")
    testGT_ri = np.load(join(args.data_dir, "testGT.npy"), mmap_mode="r")
    n_train = int(train_raw.shape[0])
    train_data = np.concatenate([np.asarray(train_raw), np.asarray(val)], axis=0)
    print(f"train_data: {train_data.shape} (train+val)", flush=True)
    print(f"test_data : {test.shape}", flush=True)
    print(f"testGT_ri : {testGT_ri.shape}", flush=True)
    return test, testGT_ri, train_data, n_train


def load_test_only(args):

    test = np.load(join(args.data_dir, "test.npy"), mmap_mode="r")
    testGT_ri = np.load(join(args.data_dir, "testGT.npy"), mmap_mode="r")
    print(f"test_data : {test.shape} (eval_only)", flush=True)
    print(f"testGT_ri : {testGT_ri.shape}", flush=True)
    return test, testGT_ri


def resolve_te_list(args, n_echo):
    te_list = None
    if args.te_list_npy:
        te_list = np.asarray(np.load(args.te_list_npy)).reshape(-1).tolist()
    elif args.te_list:
        te_list = parse_float_list(args.te_list, name="--te_list")
    if te_list is not None and len(te_list) != int(n_echo):
        raise ValueError(f"TE list length {len(te_list)} != n_echo {n_echo}.")
    print("Overrides:", flush=True)
    print(f"  B0={args.b0}", flush=True)
    print(f"  te_list=" + (",".join(f"{x:.8f}" for x in te_list) if te_list else "<default>"), flush=True)
    return te_list


def load_roi_masks(args):
    def _load(name):
        p = join(args.data_dir, f"{name}_mask.npy")
        if not os.path.isfile(p):
            return None
        m = np.asarray(np.load(p, mmap_mode="r"))
        if m.ndim >= 1 and m.shape[-1] == 1:
            m = np.squeeze(m, axis=-1)
        return m
    roi_train = _load("train")
    roi_val = _load("val")
    roi_test = _load("test")
    if roi_test is not None:
        print(f"roi_test: {join(args.data_dir, 'test_mask.npy')} shape={roi_test.shape}", flush=True)
    return roi_train, roi_val, roi_test


@torch.no_grad()
def normalize_input_only(x_pack: torch.Tensor):

    (m_re, m_im) = NORM_IN[0]
    (s_re, s_im) = NORM_IN[1]
    x = x_pack.clone()
    x[:, 0::2, :, :] = (x[:, 0::2, :, :] - m_re) / s_re
    x[:, 1::2, :, :] = (x[:, 1::2, :, :] - m_im) / s_im
    return x


@torch.no_grad()
def normalize_wf_gt_ri(wf_gt_np, device):

    wf_gt = torch.from_numpy(wf_gt_np.astype(np.float32)).to(device)
    (g_re, g_im) = NORM_GT[0]
    (gs_re, gs_im) = NORM_GT[1]
    wf_gt = wf_gt.clone()
    wf_gt[:, 0, :, :] = (wf_gt[:, 0, :, :] - g_re) / gs_re
    wf_gt[:, 2, :, :] = (wf_gt[:, 2, :, :] - g_re) / gs_re
    wf_gt[:, 1, :, :] = (wf_gt[:, 1, :, :] - g_im) / gs_im
    wf_gt[:, 3, :, :] = (wf_gt[:, 3, :, :] - g_im) / gs_im
    return wf_gt


class UTDLossKspace(nn.Module):


    def __init__(self, n_echo=8, eps=1e-6, *, b0=3.0, te_list=None):
        super().__init__()
        self.n_echo = int(n_echo)
        self.nrmse = NRMSELoss(eps=eps)


        am = torch.tensor([0.087, 0.693, 0.128, 0.004, 0.039, 0.048], dtype=torch.float32)
        fm_ppm = torch.tensor([-3.8, -3.4, -2.6, -1.94, -0.39, 0.6], dtype=torch.float32)
        fm_hz = fm_ppm * 42.57748 * float(b0)

        if te_list is not None:
            te_vals = [float(x) for x in te_list]
            if len(te_vals) != self.n_echo:
                raise ValueError(f"te_list length {len(te_vals)} != n_echo {self.n_echo}")
            te = torch.tensor(te_vals, dtype=torch.float32)
        elif self.n_echo == 8:
            te = torch.tensor([0.001, 0.0018, 0.0026, 0.0034, 0.0041, 0.0049, 0.0057, 0.0065],
                              dtype=torch.float32)
        else:
            te = torch.linspace(0.001, 0.0065, steps=self.n_echo, dtype=torch.float32)

        self.register_buffer("am", am)
        self.register_buffer("fm_hz", fm_hz)
        self.register_buffer("te", te)


        pi = float(np.pi)
        fat_coeff = []
        for i in range(self.n_echo):
            phase = 2.0 * pi * self.fm_hz * self.te[i]
            c = torch.cos(phase) + 1j * torch.sin(phase)
            fat_coeff.append(torch.sum(self.am.to(c.dtype) * c))
        self.register_buffer("fat_coeff", torch.stack(fat_coeff, dim=0))

    def forward(self, pred_params, k0_pack, sampling_mask_pack):
        B, _, H, W = pred_params.shape
        E = int(k0_pack.shape[1] // 2)
        assert E == self.n_echo, f"k0 echo dim {E} != n_echo {self.n_echo}"

        wat = torch.complex(pred_params[:, 0], pred_params[:, 1])
        fat = torch.complex(pred_params[:, 2], pred_params[:, 3])
        frq0 = pred_params[:, 4]
        r2s = torch.clamp(pred_params[:, 5], min=0.0)

        pi = float(np.pi)
        sig = []
        for i in range(self.n_echo):
            te_i = self.te[i]
            decay = torch.exp((-r2s) * te_i)
            phi = 2.0 * pi * frq0 * te_i
            field = torch.cos(phi) + 1j * torch.sin(phi)
            sig.append((wat + fat * self.fat_coeff[i]) * decay * field)
        signal_c = torch.stack(sig, dim=1)
        k_pred = complex_to_ri_pack(fft2c(signal_c))
        return self.nrmse(k_pred * sampling_mask_pack, k0_pack)


def psnr_raw(pred_mag, gt_mag, eps: float = 1e-12) -> float:


    gt_mag = np.asarray(gt_mag)
    if gt_mag.size == 0:
        return float("nan")
    mse = float(np.mean((gt_mag.astype(np.float64) - np.asarray(pred_mag).astype(np.float64)) ** 2))
    peak = float(np.max(np.abs(gt_mag)) ** 2)
    if peak < eps:
        return float("nan")
    if mse < eps:
        return float("inf")
    return 10.0 * np.log10(peak / mse)


def roi_raw_to_2d_mask(roi_raw, H: int, W: int):

    if roi_raw is None:
        return np.ones((int(H), int(W)), dtype=np.float32)
    m = roi_raw
    if isinstance(m, torch.Tensor):
        m = m.detach().cpu().numpy()
    m = np.asarray(m)
    m = np.squeeze(m)
    if m.ndim < 2:
        return np.ones((int(H), int(W)), dtype=np.float32) * float(np.any(m > 0))

    shp = m.shape
    ax_h = ax_w = None
    for i in range(m.ndim):
        for j in range(i + 1, m.ndim):
            if int(shp[i]) == int(H) and int(shp[j]) == int(W):
                ax_h, ax_w = i, j
                break
            if int(shp[i]) == int(W) and int(shp[j]) == int(H):
                ax_h, ax_w = j, i
                break
        if ax_h is not None:
            break
    if ax_h is None:
        ax_h, ax_w = m.ndim - 2, m.ndim - 1

    m2 = np.moveaxis(m, (ax_h, ax_w), (-2, -1))
    if m2.shape[-2:] == (int(W), int(H)):
        m2 = np.swapaxes(m2, -2, -1)
    if m2.ndim > 2:
        m2 = np.any(m2, axis=tuple(range(m2.ndim - 2)))
    m_bool = (m2 > 0.5)

    if m_bool.shape != (int(H), int(W)):
        th, tw = int(H), int(W)
        mh, mw = int(m_bool.shape[0]), int(m_bool.shape[1])
        if mh > th:
            s = (mh - th) // 2
            m_bool = m_bool[s:s + th, :]
        elif mh < th:
            m_bool = np.pad(m_bool, (((th - mh) // 2, (th - mh) - (th - mh) // 2), (0, 0)),
                            mode="constant", constant_values=False)
        mh, mw = m_bool.shape
        if mw > tw:
            s = (mw - tw) // 2
            m_bool = m_bool[:, s:s + tw]
        elif mw < tw:
            m_bool = np.pad(m_bool, ((0, 0), ((tw - mw) // 2, (tw - mw) - (tw - mw) // 2)),
                            mode="constant", constant_values=False)
    if m_bool.shape != (int(H), int(W)):
        return np.ones((int(H), int(W)), dtype=np.float32)
    return m_bool.astype(np.float32)


def _norm01(x: np.ndarray, roi2d=None, eps: float = 1e-8) -> np.ndarray:
    x = x.astype(np.float32)
    use_roi = (roi2d is not None and np.asarray(roi2d).shape == x.shape
               and np.asarray(roi2d).size >= 10)
    if use_roi:
        vals = x[np.asarray(roi2d) > 0.5]


    if use_roi and vals.size > 0:
        lo, hi = np.percentile(vals, 1.0), np.percentile(vals, 99.0)
    else:
        lo, hi = np.percentile(x, 1.0), np.percentile(x, 99.0)
    if hi - lo < eps:
        return np.zeros_like(x, dtype=np.float32)
    y = np.clip((x - lo) / (hi - lo), 0.0, 1.0).astype(np.float32)
    if roi2d is not None and np.asarray(roi2d).shape == x.shape:
        y = y * (np.asarray(roi2d) > 0.5).astype(np.float32)
    return y


@torch.no_grad()
def save_visualization_row_unsuper(out_path, x_in_pack, x_rec_pack, x_gt_pack, params,
                                   wf_gt_norm, roi_mask=None, sample_idx=0, echo_idx=0):

    H, W = int(x_in_pack.shape[-2]), int(x_in_pack.shape[-1])
    roi2d = roi_raw_to_2d_mask(roi_mask, H, W) if roi_mask is not None else None

    def _mag(t, s, e):
        return np.abs(ri_pack_to_complex(t)[s, e].detach().cpu().numpy()).astype(np.float32)

    in_mag = _mag(x_in_pack, sample_idx, echo_idx)
    rec_mag = _mag(x_rec_pack, sample_idx, echo_idx)
    gt_mag = _mag(x_gt_pack, sample_idx, echo_idx)
    rec_ps, rec_ss = float(psnr_raw(rec_mag, gt_mag)), float(ssim_like_wf_reco(rec_mag, gt_mag))

    p = params[sample_idx].detach().cpu().numpy()
    w_pred_mag = np.sqrt(p[0] ** 2 + p[1] ** 2)
    f_pred_mag = np.sqrt(p[2] ** 2 + p[3] ** 2)
    b0_pred = p[4]
    r2s_pred = np.clip(p[5], 0.0, None)

    w_met = f_met = None
    w_gt_mag = np.zeros_like(w_pred_mag, dtype=np.float32)
    f_gt_mag = np.zeros_like(f_pred_mag, dtype=np.float32)
    if wf_gt_norm is not None:
        gt_wf = wf_gt_norm[sample_idx].detach().cpu().numpy()
        w_gt_mag = np.sqrt(gt_wf[0] ** 2 + gt_wf[1] ** 2)
        f_gt_mag = np.sqrt(gt_wf[2] ** 2 + gt_wf[3] ** 2)

        def _wf_met(pred_mag, gt_mag):

            if roi2d is not None:
                _idx = roi2d > 0.5
                ps = psnr_raw(pred_mag[_idx], gt_mag[_idx])
                ss = ssim_like_wf_reco(pred_mag * roi2d, gt_mag * roi2d)
            else:
                ps = psnr_raw(pred_mag, gt_mag)
                ss = ssim_like_wf_reco(pred_mag, gt_mag)
            return float(ps), float(ss)


        if roi2d is not None:
            w_pred_mag = w_pred_mag * roi2d
            f_pred_mag = f_pred_mag * roi2d
            w_gt_mag = w_gt_mag * roi2d
            f_gt_mag = f_gt_mag * roi2d
        w_met = _wf_met(np.sqrt(p[0] ** 2 + p[1] ** 2), np.sqrt(gt_wf[0] ** 2 + gt_wf[1] ** 2))
        f_met = _wf_met(np.sqrt(p[2] ** 2 + p[3] ** 2), np.sqrt(gt_wf[2] ** 2 + gt_wf[3] ** 2))

    imgs = [
        (_norm01(in_mag, roi2d), "Input", None),
        (_norm01(rec_mag, roi2d), "Rec Pred", (rec_ps, rec_ss)),
        (_norm01(gt_mag, roi2d), "Rec GT", None),
        (_norm01(w_pred_mag, roi2d), "Water Pred", w_met),
        (_norm01(w_gt_mag, roi2d), "Water GT", None),
        (_norm01(f_pred_mag, roi2d), "Fat Pred", f_met),
        (_norm01(f_gt_mag, roi2d), "Fat GT", None),
        (_norm01(b0_pred, roi2d), "B0 Pred", None),
        (_norm01(r2s_pred, roi2d), "R2* Pred", None),
    ]

    save_image_panel(out_path, imgs, ncols=9)
