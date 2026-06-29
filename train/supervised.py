# Supervised GC-MEBCRN training with paired water-fat references.
# Contains data loading, optimization, evaluation, and visualization logic.

import os
import time
import argparse
from os.path import join

import numpy as np
import torch
import torch.optim as optim

from train.metrics import complex_psnr
from models.gc_mebcrn import GC_MEBCRN
from train.utils import (
    NRMSELoss, ri_pack_to_complex, apply_kspace_undersampling,
    load_norm_stats, norm_stats_from_ri, build_wf_gt_from_ri, wf_ri_to_complex_np,
    save_metrics_to_csv, log_epoch, infer_save_dir, lr_at_epoch,
    set_optimizer_lr, maybe_load_pretrained_checkpoint,
    setup_logging, setup_runtime,
    load_sampling_masks, assert_echo_consistency, save_checkpoint,
    build_batch, ssim_like_wf_reco, compute_rec_metric_values_batch,
    nanmean_or_nan, init_global_psnr_stats, update_global_psnr_stats,
    global_psnr_from_stats, save_image_panel,
)


NORM_IN = None
NORM_GT = None


def run(args):

    global NORM_IN, NORM_GT
    save_dir = infer_save_dir(args.sampling_mask_train_path, args.run_root, args.exp_suffix) \
        if args.save_dir is None else args.save_dir
    args.save_dir = save_dir
    setup_logging(save_dir)
    device = setup_runtime(args)


    train_data, trainGT_ri, test_data, testGT_ri = load_datasets(args)
    sampling_mask_train, sampling_mask_test = load_sampling_masks(args)
    assert_echo_consistency(sampling_mask_train, sampling_mask_test, train_data.shape[-1])
    args.n_echo = int(train_data.shape[-1])


    NORM_IN, NORM_GT = resolve_norm_stats(args, train_data, trainGT_ri)
    print("Norm stats (from train split):", flush=True)
    print(f"  input mean={NORM_IN[0]} std={NORM_IN[1]}", flush=True)
    print(f"  GT    mean={NORM_GT[0]} std={NORM_GT[1]}", flush=True)


    model = GC_MEBCRN(n_echo=args.n_echo, num_gc_units=args.num_gc_units,
                      nc=args.nc, nr=args.nr, use_recon=args.use_recon).to(device)
    maybe_load_pretrained_checkpoint(model, args.pretrained_ckpt, strict=bool(args.strict_pretrained))
    criterion_wf = NRMSELoss().to(device)
    criterion_rec = NRMSELoss().to(device)
    optimizer = optim.Adam(model.parameters(), lr=args.lr, betas=(0.9, 0.999))

    train_indices = np.arange(train_data.shape[0], dtype=np.int64)
    test_indices = np.arange(test_data.shape[0], dtype=np.int64)
    print(f"Train samples: {len(train_indices)} | Test samples: {len(test_indices)}", flush=True)
    print("Start training...", flush=True)

    csv_path, vis_dir = join(save_dir, "metrics.csv"), join(save_dir, "vis")
    os.makedirs(vis_dir, exist_ok=True)

    for epoch in range(args.num_epoch):
        t_start = time.time()
        lr = lr_at_epoch(args.lr, epoch, args.lr_min)
        set_optimizer_lr(optimizer, lr)


        train_loss, train_wf, train_rec = train_one_epoch(
            model, args, train_indices, train_data, sampling_mask_train, trainGT_ri,
            device, criterion_wf, criterion_rec, optimizer)


        (test_loss, test_wf, test_rec, psnr_w, psnr_f, psnr_avg,
         ssim_w, ssim_f, ssim_avg, rec_psnr, rec_ssim) = evaluate(
            model, args, epoch, test_indices, test_data, sampling_mask_test, testGT_ri,
            device, criterion_wf, criterion_rec, vis_dir)

        elapsed = time.time() - t_start
        log_epoch(epoch + 1, args.num_epoch, lr, args.lr_min, elapsed,
                  train_loss, train_wf, train_rec, test_loss, test_wf, test_rec,
                  psnr_w, psnr_f, psnr_avg, ssim_w, ssim_f, ssim_avg, rec_psnr, rec_ssim)
        save_metrics_to_csv(csv_path, epoch + 1, lr,
                            train_loss, train_wf, train_rec, test_loss, test_wf, test_rec,
                            psnr_w, psnr_f, psnr_avg, ssim_w, ssim_f, ssim_avg,
                            rec_psnr, rec_ssim, elapsed)
        save_checkpoint(model, optimizer, args, save_dir, epoch)


def train_one_epoch(model, args, train_indices, train_data, sampling_mask_train,
                    trainGT_ri, device, criterion_wf, criterion_rec, optimizer):
    model.train()
    np.random.shuffle(train_indices)
    t_loss = t_wf = t_rec = 0.0
    t_count = 0

    for b0 in range(0, len(train_indices), args.batch_size):
        idx = train_indices[b0:b0 + args.batch_size]
        if len(idx) == 0:
            break
        x_clean_pack, sm_pack, wf_gt = build_batch(
            train_data, sampling_mask_train, idx, device, gt_ri=trainGT_ri)
        with torch.no_grad():
            x_clean_pack, wf_gt = normalize_image_domain(x_clean_pack, wf_gt)
            k0_pack, x_zf_pack = apply_kspace_undersampling(x_clean_pack, sm_pack)

        x_rec, wf_pred = model(x_zf_pack, k0_pack, sm_pack)
        loss = train_step(optimizer,
                          float(args.lambda_wf) * criterion_wf(wf_pred, wf_gt)
                          + float(args.lambda_rec) * criterion_rec(x_rec, x_clean_pack))

        bs = len(idx)
        t_loss += float(loss) * bs
        t_wf += float(criterion_wf(wf_pred, wf_gt).detach()) * bs
        t_rec += float(criterion_rec(x_rec, x_clean_pack).detach()) * bs
        t_count += bs

    denom = max(t_count, 1)
    return t_loss / denom, t_wf / denom, t_rec / denom


def evaluate(model, args, epoch, test_indices, test_data, sampling_mask_test,
             testGT_ri, device, criterion_wf, criterion_rec, vis_dir):
    model.eval()
    v_loss = v_wf = v_rec = 0.0
    psnr_w_stats = init_global_psnr_stats()
    psnr_f_stats = init_global_psnr_stats()
    psnr_all_stats = init_global_psnr_stats()
    ssim_w_l, ssim_f_l, ssim_avg_l = [], [], []
    rec_psnr_l, rec_ssim_l = [], []
    v_count = 0

    do_vis = (bool(args.save_fig) and (epoch + 1) >= args.vis_after_epoch
              and (epoch + 1) % args.vis_every == 0)
    vis_saved = 0

    def _psnr(pr, g):
        return complex_psnr(g, pr, peak="max")

    with torch.no_grad():
        for b0 in range(0, len(test_indices), args.batch_size):
            idx = test_indices[b0:b0 + args.batch_size]
            if len(idx) == 0:
                break
            x_clean_pack, sm_pack, wf_gt = build_batch(
                test_data, sampling_mask_test, idx, device, gt_ri=testGT_ri)
            x_clean_pack, wf_gt = normalize_image_domain(x_clean_pack, wf_gt)
            k0_pack, x_zf_pack = apply_kspace_undersampling(x_clean_pack, sm_pack)

            x_rec, wf_pred = model(x_zf_pack, k0_pack, sm_pack)
            loss = float(args.lambda_wf) * criterion_wf(wf_pred, wf_gt) \
                 + float(args.lambda_rec) * criterion_rec(x_rec, x_clean_pack)

            if do_vis and vis_saved < int(args.vis_num):
                for si in range(len(idx)):
                    if vis_saved >= int(args.vis_num):
                        break
                    save_visualization_row(
                        join(vis_dir, f"epoch_{epoch+1:04d}_sample_{vis_saved:03d}.png"),
                        x_zf_pack, x_rec, x_clean_pack, wf_pred, wf_gt,
                        sample_idx=si, echo_idx=int(args.vis_echo))
                    vis_saved += 1

            bs = len(idx)
            v_loss += float(loss) * bs
            v_wf += float(criterion_wf(wf_pred, wf_gt).detach()) * bs
            v_rec += float(criterion_rec(x_rec, x_clean_pack).detach()) * bs

            w_pred, f_pred = wf_ri_to_complex_np(wf_pred)
            w_gt, f_gt = wf_ri_to_complex_np(wf_gt)
            for i in range(bs):
                w_ps = complex_psnr(w_gt[i], w_pred[i], peak="max")
                f_ps = complex_psnr(f_gt[i], f_pred[i], peak="max")
                w_pred_mag = np.abs(w_pred[i]).astype(np.float32)
                w_gt_mag = np.abs(w_gt[i]).astype(np.float32)
                f_pred_mag = np.abs(f_pred[i]).astype(np.float32)
                f_gt_mag = np.abs(f_gt[i]).astype(np.float32)
                update_global_psnr_stats(psnr_w_stats, w_pred_mag, w_gt_mag)
                update_global_psnr_stats(psnr_f_stats, f_pred_mag, f_gt_mag)
                update_global_psnr_stats(psnr_all_stats, w_pred_mag, w_gt_mag)
                update_global_psnr_stats(psnr_all_stats, f_pred_mag, f_gt_mag)
                w_ss = (np.nan if np.isnan(w_ps) else
                        ssim_like_wf_reco(w_pred_mag, w_gt_mag))
                f_ss = (np.nan if np.isnan(f_ps) else
                        ssim_like_wf_reco(f_pred_mag, f_gt_mag))
                ssim_w_l.append(w_ss)
                ssim_f_l.append(f_ss)
                ssim_avg_l.append(0.5 * (w_ss + f_ss))

            rp, rs = compute_rec_metric_values_batch(
                x_rec, x_clean_pack, _psnr, ssim_like_wf_reco)
            rec_psnr_l.append(rp)
            rec_ssim_l.append(rs)
            v_count += bs

    denom = max(v_count, 1)
    def _concat_metric_chunks(chunks):
        if not chunks:
            return np.asarray([], dtype=np.float64)
        flat = [np.asarray(x, dtype=np.float64).reshape(-1) for x in chunks
                if np.asarray(x).size > 0]
        return np.concatenate(flat) if flat else np.asarray([], dtype=np.float64)

    psnr_w = global_psnr_from_stats(psnr_w_stats)
    psnr_f = global_psnr_from_stats(psnr_f_stats)
    psnr_avg = global_psnr_from_stats(psnr_all_stats)
    ssim_w = nanmean_or_nan(ssim_w_l)
    ssim_f = nanmean_or_nan(ssim_f_l)
    ssim_avg = nanmean_or_nan([ssim_w, ssim_f])
    rec_psnr = nanmean_or_nan(_concat_metric_chunks(rec_psnr_l))
    rec_ssim = nanmean_or_nan(_concat_metric_chunks(rec_ssim_l))
    return (v_loss / denom, v_wf / denom, v_rec / denom,
            psnr_w, psnr_f, psnr_avg,
            ssim_w, ssim_f, ssim_avg,
            rec_psnr, rec_ssim)


def parse_args(argv=None):
    parser = argparse.ArgumentParser(description="Supervised GC-MEBCRN training.")
    parser.add_argument("--num_epoch", type=int, default=150)
    parser.add_argument("--batch_size", type=int, default=8)
    parser.add_argument("--lr", type=float, default=1e-3)
    parser.add_argument("--lr_min", type=float, default=2e-4)
    parser.add_argument("--lambda_rec", type=float, default=1.0)
    parser.add_argument("--lambda_wf", type=float, default=0.1)

    parser.add_argument("--run_root", type=str, default="./runs_supervised")
    parser.add_argument("--save_dir", type=str, default=None)
    parser.add_argument("--exp_suffix", type=str, default="")

    parser.add_argument("--data_dir", type=str, default="./dataset")
    parser.add_argument("--norm_in_json", type=str, default=None,
                        help="Optional input RI mean/std JSON. If absent, stats are "
                             "computed from train+val at runtime.")
    parser.add_argument("--norm_gt_json", type=str, default=None,
                        help="Optional GT RI mean/std JSON. If absent, stats are "
                             "computed from train+val GT at runtime.")
    parser.add_argument("--gt_source", type=str, default="default", choices=["default", "gc_full"])
    parser.add_argument("--gt_conj", action="store_true")

    parser.add_argument("--sampling_mask_train_path", type=str, required=True)
    parser.add_argument("--sampling_mask_test_path", type=str, default=None,
                        help="Optional explicit paired test mask. If absent, it is "
                             "inferred from --sampling_mask_train_path.")
    parser.add_argument("--no_tf32", action="store_true", default=False)

    parser.add_argument("--use_recon", action=argparse.BooleanOptionalAction, default=True)
    parser.add_argument("--num_gc_units", type=int, default=7)
    parser.add_argument("--nc", type=int, default=10)
    parser.add_argument("--nr", type=int, default=4)

    parser.add_argument("--save_after_epoch", type=int, default=10)
    parser.add_argument("--save_every", type=int, default=10)

    parser.add_argument("--save_fig", action=argparse.BooleanOptionalAction, default=True)
    parser.add_argument("--vis_after_epoch", type=int, default=100)
    parser.add_argument("--vis_every", type=int, default=10)
    parser.add_argument("--vis_num", type=int, default=8)
    parser.add_argument("--vis_echo", type=int, default=0)

    parser.add_argument("--n_echo", type=int, default=0)
    parser.add_argument("--pretrained_ckpt", type=str, default=None)
    parser.add_argument("--strict_pretrained", action="store_true")

    parser.add_argument("--gpu_id", type=int, default=0)
    parser.add_argument("--seed", type=int, default=1234)
    args = parser.parse_args(argv)
    if args.vis_every <= 0:
        parser.error("--vis_every must be > 0")
    if args.save_every <= 0:
        parser.error("--save_every must be > 0")
    return args


def load_datasets(args):


    train_raw = np.load(join(args.data_dir, "train.npy"), mmap_mode="r")
    val = np.load(join(args.data_dir, "val.npy"), mmap_mode="r")
    test = np.load(join(args.data_dir, "test.npy"), mmap_mode="r")
    trainGT = load_wf_gt(args.data_dir, "train", args.gt_source, args.gt_conj)
    valGT = load_wf_gt(args.data_dir, "val", args.gt_source, args.gt_conj)
    testGT = load_wf_gt(args.data_dir, "test", args.gt_source, args.gt_conj)
    if args.gt_conj:
        print("GT conjugation enabled", flush=True)

    train = np.concatenate([np.asarray(train_raw), np.asarray(val)], axis=0)
    trainGT = np.concatenate([np.asarray(trainGT), np.asarray(valGT)], axis=0)
    del val, valGT
    print(f"train+val: {train.shape} | GT: {trainGT.shape}", flush=True)
    print(f"test     : {test.shape} | GT: {testGT.shape}", flush=True)
    return train, trainGT, test, testGT


def load_wf_gt(data_dir, split, gt_source="default", gt_conj=False):
    path = (join(data_dir, f"{split}_gc_GT.npy") if gt_source == "gc_full"
            else join(data_dir, f"{split}GT.npy"))
    if not os.path.isfile(path):
        raise FileNotFoundError(f"GT file not found: {path}")
    arr = np.load(path, mmap_mode="r")
    if gt_conj:
        arr = np.array(arr, dtype=np.float32, copy=True)
        arr[:, 1, :, :, :] *= -1.0
    return arr


def resolve_norm_stats(args, train_data, trainGT_ri):


    if args.norm_in_json and os.path.isfile(args.norm_in_json):
        in_stats = load_norm_stats(args.norm_in_json)
        print(f"Loaded input norm stats from {args.norm_in_json}", flush=True)
    else:
        in_stats = norm_stats_from_ri(train_data)
        print("Computed input norm stats from train+val data", flush=True)

    if args.norm_gt_json and os.path.isfile(args.norm_gt_json):
        gt_stats = load_norm_stats(args.norm_gt_json)
        print(f"Loaded GT norm stats from {args.norm_gt_json}", flush=True)
    else:
        gt_stats = norm_stats_from_ri(trainGT_ri)
        print("Computed GT norm stats from train+val GT data", flush=True)
    return in_stats, gt_stats


@torch.no_grad()
def normalize_image_domain(x_clean_pack: torch.Tensor, wf_gt: torch.Tensor):


    mean1, std1 = NORM_IN
    mean2, std2 = NORM_GT

    x_clean_pack = x_clean_pack.clone()
    x_clean_pack[:, 0::2, :, :] = (x_clean_pack[:, 0::2, :, :] - mean1[0]) / std1[0]
    x_clean_pack[:, 1::2, :, :] = (x_clean_pack[:, 1::2, :, :] - mean1[1]) / std1[1]

    wf_gt = wf_gt.clone()
    wf_gt[:, 0, :, :] = (wf_gt[:, 0, :, :] - mean2[0]) / std2[0]
    wf_gt[:, 2, :, :] = (wf_gt[:, 2, :, :] - mean2[0]) / std2[0]
    wf_gt[:, 1, :, :] = (wf_gt[:, 1, :, :] - mean2[1]) / std2[1]
    wf_gt[:, 3, :, :] = (wf_gt[:, 3, :, :] - mean2[1]) / std2[1]
    return x_clean_pack, wf_gt


def train_step(optimizer, loss):
    optimizer.zero_grad(set_to_none=True)
    loss.backward()
    optimizer.step()
    return loss.detach()


@torch.no_grad()
def save_visualization_row(out_path, x_in_pack, x_rec_pack, x_gt_pack, wf_pred, wf_gt,
                           sample_idx, echo_idx=0):

    def _mag(t, si, ei):
        return np.abs(ri_pack_to_complex(t.float())[si, ei].detach().cpu().numpy()).astype(np.float32)

    in_mag = _mag(x_in_pack, sample_idx, echo_idx)
    rec_mag = _mag(x_rec_pack, sample_idx, echo_idx)
    gt_mag = _mag(x_gt_pack, sample_idx, echo_idx)

    w_pred, f_pred = wf_ri_to_complex_np(wf_pred[sample_idx:sample_idx+1])
    w_gt, f_gt = wf_ri_to_complex_np(wf_gt[sample_idx:sample_idx+1])
    w_pred_mag = np.abs(w_pred[0]).astype(np.float32)
    w_gt_mag = np.abs(w_gt[0]).astype(np.float32)
    f_pred_mag = np.abs(f_pred[0]).astype(np.float32)
    f_gt_mag = np.abs(f_gt[0]).astype(np.float32)

    def _met(g, p):
        return (complex_psnr(g, p, peak="max"),
                ssim_like_wf_reco(np.abs(p).astype(np.float32), np.abs(g).astype(np.float32)))

    w_ps, w_ss = _met(w_gt[0], w_pred[0])
    f_ps, f_ss = _met(f_gt[0], f_pred[0])
    imgs = [
        (in_mag, "Input", None),
        (rec_mag, "Rec Pred", (complex_psnr(ri_pack_to_complex(x_gt_pack.float())[sample_idx, echo_idx].detach().cpu().numpy(),
                                            ri_pack_to_complex(x_rec_pack.float())[sample_idx, echo_idx].detach().cpu().numpy(),
                                            peak="max"),
                                ssim_like_wf_reco(rec_mag, gt_mag))),
        (gt_mag, "Rec GT", None),
        (w_pred_mag, "Water Pred", (w_ps, w_ss)),
        (w_gt_mag, "Water GT", None),
        (f_pred_mag, "Fat Pred", (f_ps, f_ss)),
        (f_gt_mag, "Fat GT", None),
    ]

    save_image_panel(out_path, imgs, ncols=7)
