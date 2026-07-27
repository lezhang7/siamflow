"""
Frequency-mask blurring operator for iter 2 (A+) forward process.

    B(t, x0) = IDCT( M_phi(t) ⊙ DCT(x0) )

Applied globally (same M per image, broadcast over all patches). Uses the
orthonormal DCT from util.dct — so the operator is linear, self-adjoint, and
can be composed with Gaussian noise without changing the noise covariance.
"""
import torch

from util.dct import patchify_dct, unpatchify_idct


def apply_frequency_mask(x: torch.Tensor, M: torch.Tensor, patch_size: int,
                         dct_M: torch.Tensor, in_chans: int) -> torch.Tensor:
    """x: (B, C, H, W)
    M:         (B, D)  where D = C*P*P, OR (B, P*P) shared across channels.
    patch_size P,  dct_M: the (P, P) orthonormal DCT basis buffer.

    Returns:   (B, C, H, W)  blurred signal
    """
    B, C, H, W = x.shape
    P = patch_size
    D_full = C * P * P

    coef = patchify_dct(x, P, dct_M)              # (B, N, D_full)
    N = coef.shape[1]

    if M.shape[-1] == D_full:
        M_b = M.unsqueeze(1)                      # (B, 1, D_full) broadcast over N patches
    elif M.shape[-1] == P * P:
        # shared across channels: replicate mask C times along the channel axis of D
        M_b = M.unsqueeze(1).unsqueeze(2)         # (B, 1, 1, P*P)
        M_b = M_b.expand(-1, 1, C, -1).reshape(B, 1, D_full)
    else:
        raise ValueError(f"M last dim {M.shape[-1]} must be {D_full} or {P*P}")

    masked = coef * M_b                           # (B, N, D_full)
    return unpatchify_idct(masked, P, C, dct_M)   # (B, C, H, W)
