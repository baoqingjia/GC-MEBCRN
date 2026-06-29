# BCR_RCAN separation network used by GC-MEBCRN.
# Defines recurrent and convolutional blocks for water-fat separation.

import torch
import torch.nn as nn


def channel_shuffle(x, groups):

    batchsize, num_channels, height, width = x.size()
    if num_channels % groups != 0:
        raise ValueError(
            f"channel_shuffle: channels {num_channels} not divisible by groups {groups}"
        )

    channels_per_group = num_channels // groups
    x = x.view(batchsize, groups, channels_per_group, height, width)
    x = torch.transpose(x, 1, 2).contiguous()
    x = x.view(batchsize, -1, height, width)
    return x


class CRNNcell(nn.Module):


    def __init__(self, input_size, hidden_size, kernel_size, iteration_size):
        super().__init__()
        self.kernel_size = kernel_size
        padding = kernel_size // 2

        self.i2h = nn.Conv2d(input_size, hidden_size, kernel_size, padding=padding)
        self.h2h = nn.Conv2d(hidden_size, hidden_size, kernel_size, padding=padding)
        self.ih2ih = nn.Conv2d(iteration_size, hidden_size, kernel_size, padding=padding)
        self.relu = nn.ReLU(inplace=True)

    def forward(self, input, iteration, hidden):
        in_to_hid = self.i2h(input)
        hid_to_hid = self.h2h(hidden)
        ih_to_ih = self.ih2ih(iteration)
        hidden = self.relu(in_to_hid + hid_to_hid + ih_to_ih)
        return hidden


class ShuffleNetUnitB(nn.Module):


    def __init__(self, in_channels, out_channels, groups=8):
        super().__init__()
        assert out_channels % 2 == 0

        bottleneck_channels = out_channels // 2
        self.groups = groups

        self.group_conv1 = nn.Conv2d(in_channels, bottleneck_channels, 1, stride=1, groups=groups)
        self.conv3 = nn.Conv2d(bottleneck_channels, bottleneck_channels, 3, padding=1, stride=1,
                               groups=bottleneck_channels)
        self.group_conv5 = nn.Conv2d(bottleneck_channels, out_channels, 1, stride=1, groups=groups)
        self.relu = nn.ReLU(inplace=True)

    def forward(self, x):
        out = self.group_conv1(x)
        out = self.relu(out)
        out = channel_shuffle(out, groups=self.groups)

        out = self.conv3(out)

        out = self.group_conv5(out)
        out = channel_shuffle(out, groups=self.groups)

        if x.shape == out.shape:
            out = self.relu(x + out)
        else:
            out = self.relu(out)
        return out


class BCRNNlayer(nn.Module):
    def __init__(self, input_size, hidden_size, kernel_size, nr):
        super().__init__()
        self.hidden_size = hidden_size
        self.nr = nr

        self.fwd_cells = nn.ModuleList()
        self.bwd_cells = nn.ModuleList()

        base_hid = hidden_size // 8

        for i in range(nr):

            current_hid = base_hid + i * 2


            prev_hid = base_hid + (i - 1) * 2 if i > 0 else base_hid

            self.fwd_cells.append(CRNNcell(input_size, current_hid, kernel_size, iteration_size=prev_hid))
            self.bwd_cells.append(CRNNcell(input_size, current_hid, kernel_size, iteration_size=prev_hid))

    def _init_hidden(self, nb, current_hid, nx, ny, device):
        return torch.zeros(nb, current_hid, nx, ny).to(device)

    def forward(self, input):

        ne, nb, nc, nx, ny = input.shape
        device = input.device

        base_hid = self.hidden_size // 8


        iteration = torch.zeros(ne, nb, base_hid, nx, ny).to(device)

        for j in range(self.nr):
            current_hid = base_hid + j * 2


            output_f = []
            hidden = self._init_hidden(nb, current_hid, nx, ny, device)
            for i in range(ne):
                hidden = self.fwd_cells[j](input[i], iteration[i], hidden)
                output_f.append(hidden)
            output_f = torch.stack(output_f)


            output_b = []
            hidden = self._init_hidden(nb, current_hid, nx, ny, device)
            for i in range(ne - 1, -1, -1):
                hidden = self.bwd_cells[j](input[i], iteration[i], hidden)
                output_b.append(hidden)
            output_b = torch.stack(output_b[::-1])

            output = output_f + output_b


            iteration = output

        return iteration


class BCR_RCAN(nn.Module):
    def __init__(self, n_ch=2, nf=128, ks=3, nc=10, nr=4, groups=8, out_type: str = "wf_complex"):
        super().__init__()
        self.out_type = out_type
        if self.out_type not in ["wf_complex", "phys_params"]:
            raise ValueError(f"Unsupported out_type={out_type}. Use 'wf_complex' or 'phys_params'.")
        self.nc = nc
        self.nf = nf
        self.groups = groups


        self.bcrnn = BCRNNlayer(n_ch, 64, ks, nr)


        rnn_out_channels = (64 // 8) + (nr - 1) * 2

        total_rnn_out_channels = rnn_out_channels * groups


        if total_rnn_out_channels != nf:
            self.projection = nn.Conv2d(total_rnn_out_channels, nf, 1)
        else:
            self.projection = nn.Identity()


        self.extraction_blocks = nn.ModuleList()
        self.fusion_convs = nn.ModuleList()
        for _ in range(nc):
            self.extraction_blocks.append(ShuffleNetUnitB(nf, nf, groups=groups))
            self.fusion_convs.append(nn.Conv2d(nf, nf, 1, padding=0))


        self.conv100_x = nn.Conv2d(nf, nf, ks, padding=ks // 2)


        out_ch = 4 if self.out_type == "wf_complex" else 6
        self.final_conv = nn.Conv2d(nf, out_ch, ks, padding=ks // 2)
        self.relu = nn.ReLU(inplace=True)

    def forward(self, x):

        n_batch, n_ch, height, width, n_echo = x.size()


        x = x.permute(4, 0, 1, 2, 3).contiguous()

        rnn_out = self.bcrnn(x)


        rnn_out = rnn_out.permute(1, 0, 2, 3, 4).contiguous()
        feat = rnn_out.view(n_batch, -1, height, width)

        feat = self.projection(feat)


        mlff_sum = 0
        for i in range(self.nc):
            feat = self.extraction_blocks[i](feat)
            fusion_feat = self.relu(self.fusion_convs[i](feat))
            mlff_sum = mlff_sum + fusion_feat

        out = self.relu(self.conv100_x(mlff_sum))
        out = self.final_conv(out)
        return out
