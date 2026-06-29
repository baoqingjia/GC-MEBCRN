# GC-MEBCRN reconstruction and separation models.
# Provides supervised and physics-guided model variants.

import torch
import torch.nn as nn

from models.bcr_rcan import BCR_RCAN


def shuffle_channels(x0: torch.Tensor, groups: int) -> torch.Tensor:

    batch_size, channels, height, width = x0.size()
    if channels % groups != 0:
        raise ValueError(f"shuffle_channels: channels={channels} not divisible by groups={groups}")
    channels_per_group = channels // groups
    x0 = x0.view(batch_size, groups, channels_per_group, height, width)
    x0 = x0.transpose(1, 2).contiguous()
    x0 = x0.view(batch_size, channels, height, width)
    return x0


class DenseNet_sfcat_tran_fnum(nn.Module):


    def __init__(self, fNum: int, groups: int):


        super().__init__()
        self.groups = groups


        self.inConv = nn.Conv2d(int(fNum / 4), fNum - int(fNum / 4), 3, padding=1, groups=groups)

        self.group_conv1 = nn.Conv2d(fNum * 1, fNum * 1, 3, stride=1, padding=1, groups=groups)
        self.group_conv2 = nn.Conv2d(fNum * 2, fNum * 2, 3, stride=1, padding=1, groups=groups)
        self.group_conv3 = nn.Conv2d(fNum * 4, fNum * 4, 3, stride=1, padding=1, groups=groups)

        self.transitionLayer = nn.Conv2d(fNum * 4, fNum, 1)
        self.outConv = nn.Conv2d(fNum, int(fNum / 4), 3, padding=1)
        self.relu = nn.ReLU(inplace=True)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        n_batch, n_ch, height, width = x.size()


        x1 = self.relu(self.inConv(x))


        x0 = x.view(n_batch, self.groups, 2, height, width)
        x1 = x1.view(n_batch, self.groups, 6, height, width)


        x21 = torch.cat([x0, x1], dim=2)
        x22 = x21.view(n_batch, 8 * self.groups, height, width)

        x2 = self.relu(self.group_conv1(x22))
        x2 = shuffle_channels(x2, groups=self.groups)
        x2 = x2.view(n_batch, self.groups, 8, height, width)

        x31 = torch.cat([x21, x2], dim=2)
        x32 = x31.view(n_batch, 16 * self.groups, height, width)

        x3 = self.relu(self.group_conv2(x32))
        x3 = shuffle_channels(x3, groups=self.groups)
        x3 = x3.view(n_batch, self.groups, 16, height, width)

        x41 = torch.cat([x31, x3], dim=2)
        x42 = x41.view(n_batch, 32 * self.groups, height, width)

        x4 = self.relu(self.group_conv3(x42))

        x6 = self.relu(self.transitionLayer(x4))
        x7 = self.outConv(x6)

        return x7


class DataConsistencyLayer(nn.Module):


    def __init__(self):
        super().__init__()

    def forward(self, img_pred: torch.Tensor, k0: torch.Tensor, mask: torch.Tensor) -> torch.Tensor:


        b, c, h, w = img_pred.shape
        e = c // 2


        img_c = img_pred.view(b, e, 2, h, w).permute(0, 1, 3, 4, 2).contiguous()
        img_c = torch.view_as_complex(img_c)


        img_c_s = torch.fft.ifftshift(img_c, dim=(-2, -1))
        k_pred = torch.fft.fft2(img_c_s, norm="ortho")
        k_pred = torch.fft.fftshift(k_pred, dim=(-2, -1))


        k0_c = k0.view(b, e, 2, h, w).permute(0, 1, 3, 4, 2).contiguous()
        k0_c = torch.view_as_complex(k0_c)


        if mask.dim() == 4 and mask.shape[1] == c:
            m = mask[:, 0::2, :, :].contiguous().to(k_pred.dtype)
        else:
            m = mask.to(k_pred.dtype)


        k_dc = k_pred * (1.0 - m) + k0_c * m


        k_dc_s = torch.fft.ifftshift(k_dc, dim=(-2, -1))
        img_dc = torch.fft.ifft2(k_dc_s, norm="ortho")
        img_dc = torch.fft.fftshift(img_dc, dim=(-2, -1))

        img_ri = torch.view_as_real(img_dc).permute(0, 1, 4, 2, 3).contiguous().view(b, c, h, w)
        return img_ri


class _GC_MEBCRNBase(nn.Module):


    out_type = "wf_complex"

    def __init__(self, n_echo: int = 8, num_gc_units: int = 7, nc: int = 10, nr: int = 4, use_recon: bool = True):
        super().__init__()
        if BCR_RCAN is None:
            raise ImportError("BCR_RCAN import failed. Fix models.bcr_rcan import path first.")

        self.n_echo = n_echo
        self.use_recon = use_recon

        fNum = (2 * n_echo) * 4

        if use_recon:
            self.units = nn.ModuleList(
                [DenseNet_sfcat_tran_fnum(fNum=fNum, groups=n_echo) for _ in range(num_gc_units)])
            self.dc = DataConsistencyLayer()
        else:
            self.units = nn.ModuleList()
            self.dc = None


        self.separation_net = BCR_RCAN(
            n_ch=2, nf=16 * n_echo, ks=3, nc=nc, nr=nr,
            groups=n_echo, out_type=self.out_type,
        )

    def _recon(self, x_zf: torch.Tensor, k0: torch.Tensor, mask: torch.Tensor):

        if x_zf.dim() == 5:
            b, ch, h, w, e = x_zf.shape
            x_rec = x_zf.permute(0, 4, 1, 2, 3).contiguous().view(b, e * ch, h, w)
        else:
            x_rec = x_zf

        if self.use_recon:
            for unit in self.units:
                x_rec = unit(x_rec)
                x_rec = self.dc(x_rec, k0, mask)

        b, c, h, w = x_rec.shape
        e = c // 2
        x_sep_in = x_rec.view(b, e, 2, h, w).permute(0, 2, 3, 4, 1).contiguous()
        return x_rec, x_sep_in


class GC_MEBCRN(_GC_MEBCRNBase):


    out_type = "wf_complex"

    def forward(self, x_zf, k0, mask):
        x_rec, x_sep_in = self._recon(x_zf, k0, mask)
        return x_rec, self.separation_net(x_sep_in)


class GC_MEBCRN_PhysicsGuided(_GC_MEBCRNBase):


    out_type = "phys_params"

    def forward(self, x_zf, k0, mask):
        x_rec, x_sep_in = self._recon(x_zf, k0, mask)
        return x_rec, self.separation_net(x_sep_in)
