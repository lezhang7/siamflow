"""SMP-v2 — Self-supervised Manifold Pull (2026-06-19).

This module provides the gradient-ISOLATED, encoder-free, teacher-free SSL data
prior `D` used by SMP-v2. `D` is a small conv U-Net-lite denoising autoencoder
co-trained on the SAME clean ImageNet the generator sees, with a label-free,
time-free denoising objective at the sampler's clean-side noise grid. It has its
OWN parameters and its OWN data path; the trunk FM network never sees D's
gradient and D never sees the FM gradient (the optimizer minimizes
loss_base + lambda * L_D, and L_D depends ONLY on `x` and `D` — never on any
trunk output — so the trunk's grad is bit-identical to baseline).

At sampling time (NOT here — the call lives in Denoiser._forward_sample), the
guided predicted clean endpoint x_pred_g = z + (1-t)*v_cfg is pushed by the
bounded, singularity-free image-space residual D(x_pred_g) - x_pred_g, added at
the velocity level (no 1/(1-t) divisor), gated to the clean side (t > tau). This
moves the realized clean endpoint toward the high-density region of natural
images — a precision-improving, sign-controlled direction (Alain & Bengio
denoising-AE score motivation, validated empirically by CONTROL SIGN, not
asserted as a manifold-projection theorem).

The module is a pure data prior: NO class conditioning, NO time conditioning.
It is enabled only by --use_smp (default off); when off it is never constructed
and the trunk / sampler are byte-identical to baseline.

`gaussian_blur` is the CONTROL SMOOTH helper: a fixed depthwise Gaussian conv
used in place of D at sampling (--smp_blur) so any SMP gain over it is
attributable to D having learned data structure beyond a low-pass filter.
"""

import math

import torch
import torch.nn as nn
import torch.nn.functional as F


def _gn(num_channels, max_groups=32):
    """GroupNorm with a group count that divides num_channels (<= max_groups)."""
    groups = math.gcd(num_channels, max_groups)
    return nn.GroupNorm(groups, num_channels)


class ResBlock(nn.Module):
    """GroupNorm + SiLU conv residual block (channel-preserving)."""

    def __init__(self, channels):
        super().__init__()
        self.norm1 = _gn(channels)
        self.conv1 = nn.Conv2d(channels, channels, 3, padding=1)
        self.norm2 = _gn(channels)
        self.conv2 = nn.Conv2d(channels, channels, 3, padding=1)

    def forward(self, x):
        h = self.conv1(F.silu(self.norm1(x)))
        h = self.conv2(F.silu(self.norm2(h)))
        return x + h


class SMPDenoiser(nn.Module):
    """A SMALL conv U-Net-lite denoising autoencoder: (B, 3, H, W) -> (B, 3, H, W).

    The gradient-isolated SSL data prior of SMP-v2. Pure data prior — NO class
    conditioning and NO time conditioning. Three down / three up conv stages with
    a residual block per stage and U-Net skip connections; GroupNorm + SiLU
    throughout. Base width is `width` (--smp_width, default 64); the down path
    doubles the width at each of the three stages (width, 2w, 4w) and the bottleneck
    stays at 4w. Output has the SAME shape as the input (a plain reconstruction of
    the clean image given a corrupted view).
    """

    def __init__(self, in_channels=3, width=64):
        super().__init__()
        w1, w2, w3 = width, width * 2, width * 4

        # Stem.
        self.in_conv = nn.Conv2d(in_channels, w1, 3, padding=1)

        # Encoder: resblock at each level, then strided-conv downsample.
        self.down_res1 = ResBlock(w1)
        self.down1 = nn.Conv2d(w1, w2, 3, stride=2, padding=1)        # H -> H/2
        self.down_res2 = ResBlock(w2)
        self.down2 = nn.Conv2d(w2, w3, 3, stride=2, padding=1)        # H/2 -> H/4
        self.down_res3 = ResBlock(w3)
        self.down3 = nn.Conv2d(w3, w3, 3, stride=2, padding=1)        # H/4 -> H/8

        # Bottleneck.
        self.mid_res = ResBlock(w3)

        # Decoder: nearest-upsample + conv, concat skip, resblock at each level.
        self.up3 = nn.Conv2d(w3, w3, 3, padding=1)                    # after upsample (H/8 -> H/4)
        self.up_res3 = ResBlock(w3 + w3)                              # cat skip (down_res3 output, w3)
        self.reduce3 = nn.Conv2d(w3 + w3, w2, 3, padding=1)
        self.up2 = nn.Conv2d(w2, w2, 3, padding=1)                    # (H/4 -> H/2)
        self.up_res2 = ResBlock(w2 + w2)                              # cat skip (down_res2 output, w2)
        self.reduce2 = nn.Conv2d(w2 + w2, w1, 3, padding=1)
        self.up1 = nn.Conv2d(w1, w1, 3, padding=1)                    # (H/2 -> H)
        self.up_res1 = ResBlock(w1 + w1)                              # cat skip (down_res1 output, w1)
        self.reduce1 = nn.Conv2d(w1 + w1, w1, 3, padding=1)

        # Output head.
        self.out_norm = _gn(w1)
        self.out_conv = nn.Conv2d(w1, in_channels, 3, padding=1)

    def forward(self, x):
        # Encoder (capture pre-downsample features as skips).
        h0 = self.in_conv(x)                                          # (B, w1, H,   W)
        s1 = self.down_res1(h0)                                       # (B, w1, H,   W)
        h1 = self.down1(s1)                                           # (B, w2, H/2, W/2)
        s2 = self.down_res2(h1)                                       # (B, w2, H/2, W/2)
        h2 = self.down2(s2)                                           # (B, w3, H/4, W/4)
        s3 = self.down_res3(h2)                                       # (B, w3, H/4, W/4)
        h3 = self.down3(s3)                                           # (B, w3, H/8, W/8)

        # Bottleneck.
        m = self.mid_res(h3)                                          # (B, w3, H/8, W/8)

        # Decoder with skip connections.
        u3 = self.up3(F.interpolate(m, scale_factor=2, mode='nearest'))    # (B, w3, H/4, W/4)
        u3 = torch.cat([u3, s3], dim=1)                              # (B, 2*w3, H/4, W/4)
        u3 = self.reduce3(self.up_res3(u3))                          # (B, w2, H/4, W/4)
        u2 = self.up2(F.interpolate(u3, scale_factor=2, mode='nearest'))   # (B, w2, H/2, W/2)
        u2 = torch.cat([u2, s2], dim=1)                              # (B, 2*w2, H/2, W/2)
        u2 = self.reduce2(self.up_res2(u2))                          # (B, w1, H/2, W/2)
        u1 = self.up1(F.interpolate(u2, scale_factor=2, mode='nearest'))   # (B, w1, H,   W)
        u1 = torch.cat([u1, s1], dim=1)                              # (B, 2*w1, H,   W)
        u1 = self.reduce1(self.up_res1(u1))                          # (B, w1, H,   W)

        return self.out_conv(F.silu(self.out_norm(u1)))             # (B, in_channels, H, W)


def _gaussian_kernel1d(sigma, radius, device, dtype):
    xs = torch.arange(-radius, radius + 1, device=device, dtype=dtype)
    k = torch.exp(-0.5 * (xs / sigma) ** 2)
    return k / k.sum()


def gaussian_blur(x, sigma):
    """Fixed depthwise (per-channel) separable Gaussian blur — CONTROL SMOOTH.

    Replaces the learned D at sampling (--smp_blur): SMP must beat this to show
    D learned data structure beyond a low-pass filter. x: (B, C, H, W) -> same
    shape. The kernel is rebuilt on x's device/dtype each call (cheap; runs under
    the sampler's no_grad). reflect padding avoids dark borders.
    """
    if sigma <= 0:
        return x
    radius = max(1, int(round(3.0 * sigma)))
    k1d = _gaussian_kernel1d(sigma, radius, x.device, x.dtype)        # (2r+1,)
    C = x.size(1)
    # Horizontal then vertical depthwise conv (separable).
    kx = k1d.view(1, 1, 1, -1).expand(C, 1, 1, -1)                    # (C,1,1,2r+1)
    ky = k1d.view(1, 1, -1, 1).expand(C, 1, -1, 1)                    # (C,1,2r+1,1)
    x = F.pad(x, (radius, radius, 0, 0), mode='reflect')
    x = F.conv2d(x, kx, groups=C)
    x = F.pad(x, (0, 0, radius, radius), mode='reflect')
    x = F.conv2d(x, ky, groups=C)
    return x
