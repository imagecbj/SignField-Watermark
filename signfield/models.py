"""SAE-Net, with a ConvNeXt spatial transformer (SAN) and U-Net decoder (SEN)."""

from typing import NamedTuple

import torch
from torch import nn
from torch.nn import functional as F

from .watermark import make_anchor


class DoubleConv(nn.Module):
    def __init__(self, in_channels, out_channels):
        super().__init__()
        self.double_conv = nn.Sequential(
            nn.Conv2d(in_channels, out_channels, 3, padding=1, bias=False),
            nn.BatchNorm2d(out_channels),
            nn.ReLU(inplace=True),
            nn.Conv2d(out_channels, out_channels, 3, padding=1, bias=False),
            nn.BatchNorm2d(out_channels),
            nn.ReLU(inplace=True),
        )

    def forward(self, x):
        return self.double_conv(x)


class Down(nn.Module):
    def __init__(self, in_channels, out_channels):
        super().__init__()
        self.maxpool_conv = nn.Sequential(nn.MaxPool2d(2), DoubleConv(in_channels, out_channels))

    def forward(self, x):
        return self.maxpool_conv(x)


class Up(nn.Module):
    def __init__(self, in_channels, out_channels):
        super().__init__()
        self.up = nn.ConvTranspose2d(in_channels, in_channels // 2, kernel_size=2, stride=2)
        self.conv = DoubleConv(in_channels, out_channels)

    def forward(self, x, skip):
        x = self.up(x)
        height = skip.shape[-2] - x.shape[-2]
        width = skip.shape[-1] - x.shape[-1]
        x = F.pad(x, (width // 2, width - width // 2, height // 2, height - height // 2))
        return self.conv(torch.cat((skip, x), dim=1))


class OutConv(nn.Module):
    def __init__(self, in_channels, out_channels):
        super().__init__()
        self.conv = nn.Conv2d(in_channels, out_channels, kernel_size=1)

    def forward(self, x):
        return self.conv(x)


class UNet(nn.Module):
    def __init__(self, width):
        super().__init__()
        self.inc = DoubleConv(8, width)
        self.down1 = Down(width, width * 2)
        self.down2 = Down(width * 2, width * 4)
        self.down3 = Down(width * 4, width * 8)
        self.up2 = Up(width * 8, width * 4)
        self.up3 = Up(width * 4, width * 2)
        self.up4 = Up(width * 2, width)
        self.outc = OutConv(width, 4)

    def forward(self, x):
        skip1 = self.inc(x)
        skip2 = self.down1(skip1)
        skip3 = self.down2(skip2)
        x = self.up2(self.down3(skip3), skip3)
        x = self.up3(x, skip2)
        return self.outc(self.up4(x, skip1))


class LayerNorm2d(nn.Module):
    def __init__(self, channels, eps=1e-6):
        super().__init__()
        self.weight = nn.Parameter(torch.ones(channels))
        self.bias = nn.Parameter(torch.zeros(channels))
        self.eps = eps

    def forward(self, x):
        centered = x - x.mean(1, keepdim=True)
        variance = centered.square().mean(1, keepdim=True)
        normalized = centered / torch.sqrt(variance + self.eps)
        return self.weight[:, None, None] * normalized + self.bias[:, None, None]


class ConvNeXtBlock(nn.Module):
    def __init__(self, channels):
        super().__init__()
        self.dwconv = nn.Conv2d(channels, channels, 7, padding=3, groups=channels)
        self.norm = LayerNorm2d(channels)
        self.pwconv1 = nn.Conv2d(channels, channels * 4, 1)
        self.act = nn.GELU()
        self.pwconv2 = nn.Conv2d(channels * 4, channels, 1)
        self.gamma = nn.Parameter(torch.ones(1, channels, 1, 1))

    def forward(self, x):
        residual = self.norm(self.dwconv(x))
        residual = self.pwconv2(self.act(self.pwconv1(residual)))
        return x + self.gamma * residual


class ConvNeXtSTN(nn.Module):
    def __init__(self):
        super().__init__()
        widths = (128, 256, 512, 1024)
        depths = (3, 3, 9, 3)
        self.downsample_layers = nn.ModuleList(
            [
                nn.Sequential(
                    nn.Conv2d(12, widths[0], 4, stride=4, groups=4), LayerNorm2d(widths[0])
                ),
            ]
        )
        for in_width, out_width in zip(widths, widths[1:]):
            self.downsample_layers.append(
                nn.Sequential(LayerNorm2d(in_width), nn.Conv2d(in_width, out_width, 2, stride=2))
            )
        self.stages = nn.ModuleList(
            nn.Sequential(*(ConvNeXtBlock(width) for _ in range(depth)))
            for width, depth in zip(widths, depths)
        )
        self.norm = nn.LayerNorm(widths[-1], eps=1e-6)
        self.pool = nn.AdaptiveAvgPool2d((4, 4))
        self.head = nn.Sequential(
            nn.Flatten(),
            nn.Linear(widths[-1] * 4 * 4, 512),
            nn.GELU(),
            nn.Dropout(0.1),
            nn.Linear(512, 256),
            nn.GELU(),
            nn.Linear(256, 6),
        )
        with torch.no_grad():
            self.head[-1].weight.zero_()
            self.head[-1].bias.copy_(torch.tensor([1, 0, 0, 0, 1, 0]))

    def forward(self, x):
        for downsample, stage in zip(self.downsample_layers, self.stages):
            x = stage(downsample(x))
        x = self.norm(x.permute(0, 2, 3, 1)).permute(0, 3, 1, 2)
        return self.head(self.pool(x)).reshape(-1, 2, 3)


class SAEOutput(NamedTuple):
    logits: torch.Tensor
    aligned: torch.Tensor
    aligned_mask: torch.Tensor
    theta: torch.Tensor
    valid_mask: torch.Tensor


class SAENet(nn.Module):
    """Align the latent and recover dense user sign logits."""

    def __init__(self, latent_size=96, system_seed=999, model_nf=64, padding_mode="zeros"):
        super().__init__()
        if latent_size < 32:
            raise ValueError("The SAE-Net ConvNeXt stem requires a latent side of at least 32.")
        self.register_buffer(
            "S_anchor_tmpl", make_anchor(latent_size, system_seed), persistent=False
        )
        self.stn = ConvNeXtSTN()
        self.decoder = UNet(model_nf)
        self.padding_mode = padding_mode

    def _decode(self, softened, anchor_mask, theta):
        grid = F.affine_grid(theta, softened.shape, align_corners=True)
        aligned = F.grid_sample(softened, grid, align_corners=True, padding_mode=self.padding_mode)
        valid_mask = F.grid_sample(torch.ones_like(softened), grid, align_corners=True)
        # The anchor layout is defined in canonical coordinates.
        aligned_mask = anchor_mask * valid_mask
        logits = self.decoder(torch.cat((aligned, aligned_mask), dim=1))
        return SAEOutput(logits, aligned, aligned_mask, theta, valid_mask)

    def align_and_decode(self, latent, anchor_mask, theta):
        """Apply a supplied transform using the same SEN inputs as the forward pass."""
        mask = anchor_mask.to(latent).expand_as(latent)
        return self._decode(F.softsign(latent), mask, theta)

    def forward(self, latent, anchor_mask):
        softened = F.softsign(latent)
        mask = anchor_mask.to(latent).expand_as(latent)
        anchor_response = softened * mask
        correlation = softened * self.S_anchor_tmpl * mask
        theta = self.stn(torch.cat((anchor_response, correlation, mask), dim=1))
        return self._decode(softened, mask, theta)
