"""
2D DCT-II utilities for JiT DCT-based patchify.

The DCT matrix M is orthonormal, so inverse DCT = M.T @ coef @ M.
All functions operate on the last two spatial dims so they broadcast over batch/channel.
"""
import math
import torch


def build_dct_matrix(n: int, dtype=torch.float32) -> torch.Tensor:
    """Build N x N orthonormal DCT-II matrix M such that X = M @ x computes DCT.

    M[k, n] = sqrt(2/N) * cos(pi/N * (n + 0.5) * k), with M[0, :] scaled by 1/sqrt(2).
    """
    k = torch.arange(n, dtype=dtype).unsqueeze(1)  # (N, 1)
    idx = torch.arange(n, dtype=dtype).unsqueeze(0)  # (1, N)
    M = torch.cos(math.pi / n * (idx + 0.5) * k) * math.sqrt(2.0 / n)
    M[0] *= 1.0 / math.sqrt(2.0)
    return M  # (N, N)


def dct2d(x: torch.Tensor, M: torch.Tensor) -> torch.Tensor:
    """2D DCT along the last two dims. x shape (..., P, P) -> (..., P, P)."""
    # X = M @ x @ M.T
    return torch.einsum('ij,lk,...jk->...il', M, M, x)


def idct2d(c: torch.Tensor, M: torch.Tensor) -> torch.Tensor:
    """Inverse 2D DCT along the last two dims."""
    # x = M.T @ c @ M
    return torch.einsum('ji,kl,...jk->...il', M, M, c)


def patchify_dct(x: torch.Tensor, patch_size: int, M: torch.Tensor) -> torch.Tensor:
    """Split image into non-overlapping patches and apply 2D DCT per patch per channel.

    x: (B, C, H, W)  returns: (B, N, D) where N=(H/P)(W/P), D=C*P*P
    The D axis is organized as (c, p, p) flattened in that order.
    """
    B, C, H, W = x.shape
    P = patch_size
    assert H % P == 0 and W % P == 0
    nH, nW = H // P, W // P
    patches = x.reshape(B, C, nH, P, nW, P).permute(0, 2, 4, 1, 3, 5).contiguous()
    # patches: (B, nH, nW, C, P, P)
    coef = dct2d(patches, M)  # (B, nH, nW, C, P, P)
    return coef.reshape(B, nH * nW, C * P * P)


def unpatchify_idct(coef: torch.Tensor, patch_size: int, n_channels: int, M: torch.Tensor) -> torch.Tensor:
    """Inverse of patchify_dct.

    coef: (B, N, D)  returns: (B, C, H, W)
    """
    B, N, D = coef.shape
    P = patch_size
    C = n_channels
    assert D == C * P * P, f"coef last dim {D} != C*P*P={C*P*P}"
    nH = nW = int(math.sqrt(N))
    assert nH * nW == N, "only square token grids supported"
    c = coef.reshape(B, nH, nW, C, P, P)
    pix = idct2d(c, M)  # (B, nH, nW, C, P, P)
    pix = pix.permute(0, 3, 1, 4, 2, 5).contiguous()  # (B, C, nH, P, nW, P)
    return pix.reshape(B, C, nH * P, nW * P)
