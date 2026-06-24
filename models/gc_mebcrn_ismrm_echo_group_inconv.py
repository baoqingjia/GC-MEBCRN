# -*- coding: utf-8 -*-
"""
GC-MEBCRN (ISMRM unsuper-style) reconstruction backbone + BCR_RCAN separation.

Key idea (from GC-MEBCRN-unsper-ISMRM.txt):
  [DenseNet_sfcat_tran_fnum] + [DC] repeated num_gc_units times,
  then BCR_RCAN for water/fat separation.

This file keeps model_MEBC_GC (BCR_RCAN) unchanged.
Variant: the first 3x3 conv inside each DenseNet block is grouped by echo,
so each echo's real/imag pair is convolved independently.
"""
import torch
import torch.nn as nn

# -------------------------------------------------------------------------
# Try import BCR_RCAN (separation network)
# -------------------------------------------------------------------------
try:
    from net_pytorch.model_MEBC_GC import BCR_RCAN
except Exception:
    try:
        from models.model_MEBC_GC import BCR_RCAN
    except Exception:
        BCR_RCAN = None
        print("Warning: Could not import BCR_RCAN. Please ensure model_MEBC_GC.py is accessible.")


# -------------------------------------------------------------------------
# Utils: channel shuffle (same as ISMRM file)
# -------------------------------------------------------------------------
def shuffle_channels(x0: torch.Tensor, groups: int) -> torch.Tensor:
    """Shuffle channels of a 4-D Tensor: (N,C,H,W)"""
    batch_size, channels, height, width = x0.size()
    if channels % groups != 0:
        raise ValueError(f"shuffle_channels: channels={channels} not divisible by groups={groups}")
    channels_per_group = channels // groups
    x0 = x0.view(batch_size, groups, channels_per_group, height, width)
    x0 = x0.transpose(1, 2).contiguous()
    x0 = x0.view(batch_size, channels, height, width)
    return x0


# -------------------------------------------------------------------------
# DenseNet block used in CN_Dense (ISMRM)
# -------------------------------------------------------------------------
class DenseNet_sfcat_tran_fnum(nn.Module):
    """
    This is the SAME block used by CN_Dense in GC-MEBCRN-unsper-ISMRM.txt,
    but generalized to arbitrary n_echo (=groups).

    Input:  (B, 2*n_echo, H, W) packed RI
    Output: (B, 2*n_echo, H, W) packed RI
    """
    def __init__(self, fNum: int, groups: int):
        """
        fNum = 4 * (2*n_echo) = 8*n_echo in the original code.
        groups = n_echo
        """
        super().__init__()
        self.groups = groups

        # int(fNum/4) = 2*n_echo
        # Echo-grouped first conv: each echo's real/imag pair maps to its
        # own 6 feature channels without mixing information across echoes.
        self.inConv = nn.Conv2d(
            int(fNum / 4),
            fNum - int(fNum / 4),
            3,
            padding=1,
            groups=groups,
        )

        self.group_conv1 = nn.Conv2d(fNum * 1, fNum * 1, 3, stride=1, padding=1, groups=groups)
        self.group_conv2 = nn.Conv2d(fNum * 2, fNum * 2, 3, stride=1, padding=1, groups=groups)
        self.group_conv3 = nn.Conv2d(fNum * 4, fNum * 4, 3, stride=1, padding=1, groups=groups)

        self.transitionLayer = nn.Conv2d(fNum * 4, fNum, 1)
        self.outConv = nn.Conv2d(fNum, int(fNum / 4), 3, padding=1)
        self.relu = nn.ReLU(inplace=True)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        n_batch, n_ch, height, width = x.size()

        # inConv: (B, 2*E, H, W) -> (B, 6*E, H, W)
        x1 = self.relu(self.inConv(x))

        # Split by echo groups (E)
        # x0: (B, E, 2, H, W), x1: (B, E, 6, H, W)
        x0 = x.view(n_batch, self.groups, 2, height, width)
        x1 = x1.view(n_batch, self.groups, 6, height, width)

        # cat -> 8 per group
        x21 = torch.cat([x0, x1], dim=2)                          # (B, E, 8, H, W)
        x22 = x21.view(n_batch, 8 * self.groups, height, width)   # (B, 8E, H, W)

        x2 = self.relu(self.group_conv1(x22))
        x2 = shuffle_channels(x2, groups=self.groups)
        x2 = x2.view(n_batch, self.groups, 8, height, width)

        x31 = torch.cat([x21, x2], dim=2)                         # (B, E, 16, H, W)
        x32 = x31.view(n_batch, 16 * self.groups, height, width)  # (B, 16E, H, W)

        x3 = self.relu(self.group_conv2(x32))
        x3 = shuffle_channels(x3, groups=self.groups)
        x3 = x3.view(n_batch, self.groups, 16, height, width)

        x41 = torch.cat([x31, x3], dim=2)                         # (B, E, 32, H, W)
        x42 = x41.view(n_batch, 32 * self.groups, height, width)  # (B, 32E, H, W)

        x4 = self.relu(self.group_conv3(x42))

        x6 = self.relu(self.transitionLayer(x4))                  # (B, 8E, H, W)
        x7 = self.outConv(x6)                                     # (B, 2E, H, W)

        # residual
        return x7 


# -------------------------------------------------------------------------
# Data Consistency (DC) layer (matches gc_mebcrn.py / train_loss.py fft2c convention)
# -------------------------------------------------------------------------
class DataConsistencyLayer(nn.Module):
    """Data consistency layer in k-space."""
    def __init__(self):
        super().__init__()

    def forward(self, img_pred: torch.Tensor, k0: torch.Tensor, mask: torch.Tensor) -> torch.Tensor:
        """
        img_pred: (B, 2E, H, W) packed RI
        k0     : (B, 2E, H, W) packed RI (k-space, real/imag interleaved)
        mask   : (B, 2E, H, W) or (B, E, H, W) sampling mask (0/1)
        """
        b, c, h, w = img_pred.shape
        e = c // 2

        # img -> complex
        img_c = img_pred.view(b, e, 2, h, w).permute(0, 1, 3, 4, 2).contiguous()
        img_c = torch.view_as_complex(img_c)

        # centered FFT (same as train_loss apply_kspace_undersampling)
        img_c_s = torch.fft.ifftshift(img_c, dim=(-2, -1))
        k_pred = torch.fft.fft2(img_c_s, norm="ortho")
        k_pred = torch.fft.fftshift(k_pred, dim=(-2, -1))

        # k0 -> complex
        k0_c = k0.view(b, e, 2, h, w).permute(0, 1, 3, 4, 2).contiguous()
        k0_c = torch.view_as_complex(k0_c)

        # mask -> (B, E, H, W) in complex dtype
        if mask.dim() == 4 and mask.shape[1] == c:
            m = mask[:, 0::2, :, :].contiguous().to(k_pred.dtype)
        else:
            m = mask.to(k_pred.dtype)

        # replace sampled locations
        k_dc = k_pred * (1.0 - m) + k0_c * m

        # back to image
        k_dc_s = torch.fft.ifftshift(k_dc, dim=(-2, -1))
        img_dc = torch.fft.ifft2(k_dc_s, norm="ortho")
        img_dc = torch.fft.fftshift(img_dc, dim=(-2, -1))

        img_ri = torch.view_as_real(img_dc).permute(0, 1, 4, 2, 3).contiguous().view(b, c, h, w)
        return img_ri


# -------------------------------------------------------------------------
# Main model: DenseNet(recon)+DC repeated + BCR_RCAN
# -------------------------------------------------------------------------
class GC_MEBCRN(nn.Module):
    """
    Drop-in replacement for models.gc_mebcrn.GC_MEBCRN:
      - same forward signature: (x_zf, k0, mask) -> (x_rec, wf_ri)
      - but recon backbone matches CN_Dense in GC-MEBCRN-unsper-ISMRM.txt
    """
    def __init__(self, n_echo: int = 8, num_gc_units: int = 7, nc: int = 10, nr: int = 4, use_recon: bool = True):
        super().__init__()
        if BCR_RCAN is None:
            raise ImportError("BCR_RCAN import failed. Fix model_MEBC_GC import path first.")

        self.n_echo = n_echo
        self.use_recon = use_recon

        in_ch = 2 * n_echo      # packed RI channels
        fNum = in_ch * 4        # matches ISMRM: inChannel*4

        if use_recon:
            self.units = nn.ModuleList([DenseNet_sfcat_tran_fnum(fNum=fNum, groups=n_echo) for _ in range(num_gc_units)])
            self.dc = DataConsistencyLayer()
        else:
            self.units = nn.ModuleList()
            self.dc = None

        # Separation net (same file model_MEBC_GC)
        # Use nf divisible by n_echo to keep grouped convs valid for any echo count.
        sep_nf = 16 * n_echo
        self.separation_net = BCR_RCAN(n_ch=2, nf=sep_nf, nc=nc, nr=nr, groups=n_echo)

    def forward(self, x_zf: torch.Tensor, k0: torch.Tensor, mask: torch.Tensor):
        # x_zf can be (B,2,H,W,E) or (B,2E,H,W)
        if x_zf.dim() == 5:
            b, ch, h, w, e = x_zf.shape
            x_rec = x_zf.permute(0, 4, 1, 2, 3).contiguous().view(b, e * ch, h, w)
        else:
            x_rec = x_zf

        if self.use_recon:
            for unit in self.units:
                x_rec = unit(x_rec)
                x_rec = self.dc(x_rec, k0, mask)

        # to separation input: (B,2,H,W,E)
        b, c, h, w = x_rec.shape
        e = c // 2
        x_sep_in = x_rec.view(b, e, 2, h, w).permute(0, 2, 3, 4, 1).contiguous()
        wf_ri = self.separation_net(x_sep_in)
        return x_rec, wf_ri


class GC_MEBCRN_Unsupervised(nn.Module):
    def __init__(self, n_echo: int = 8, num_gc_units: int = 7, nc: int = 10, nr: int = 4, use_recon: bool = True):
        super().__init__()
        if BCR_RCAN is None:
            raise ImportError("BCR_RCAN import failed. Fix model_MEBC_GC import path first.")

        self.n_echo = n_echo
        self.use_recon = use_recon

        in_ch = 2 * n_echo      # packed RI channels
        fNum = in_ch * 4        # matches ISMRM: inChannel*4
        
        if use_recon:
            self.units = nn.ModuleList([DenseNet_sfcat_tran_fnum(fNum=fNum, groups=n_echo) for _ in range(num_gc_units)])
            self.dc = DataConsistencyLayer()
        else:
            self.units = nn.ModuleList()
            self.dc = None

        # Separation net (same file model_MEBC_GC)
        # Use nf divisible by n_echo to keep grouped convs valid for any echo count.
        sep_nf = 16 * n_echo
        # phys_params: 6 channels [Wr,Wi,Fr,Fi,frq0(or psi),r2*]
        self.separation_net = BCR_RCAN(n_ch=2, nf=sep_nf, ks=3, nc=nc, nr=nr, groups=n_echo, out_type="phys_params")

    def forward(self, x_zf: torch.Tensor, k0: torch.Tensor, mask: torch.Tensor):
        # x_zf can be (B,2,H,W,E) or (B,2E,H,W)
        if x_zf.dim() == 5:
            b, ch, h, w, e = x_zf.shape
            x_rec = x_zf.permute(0, 4, 1, 2, 3).contiguous().view(b, e * ch, h, w)
        else:
            x_rec = x_zf

        if self.use_recon:
            for unit in self.units:
                x_rec = unit(x_rec)
                x_rec = self.dc(x_rec, k0, mask)

        # to separation input: (B,2,H,W,E) (same layout as the supervised head)
        b, c, h, w = x_rec.shape
        e = c // 2
        x_sep_in = x_rec.view(b, e, 2, h, w).permute(0, 2, 3, 4, 1).contiguous()  # (B,2,H,W,E)

        params6 = self.separation_net(x_sep_in, test=(not self.training))  # (B,6,H,W)

        return x_rec, params6
