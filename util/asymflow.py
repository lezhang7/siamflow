"""
Frequency-asymmetric variants of AsymFlow for JiT.

Three variants (cf. asymflow_frequency_view.html):
    V1 — Static low-frequency DCT subspace.
    V2 — Time-dependent frequency cutoff (rank shrinks toward t=0, full at t=1).
    V3 — V2 schedule shared with a frequency-progressive blurring forward.

JiT convention (DIFFERENT from the AsymFlow paper):
    z_t   = t * x_0 + (1 - t) * e          t in [0, 1], t=0 noise, t=1 data
    v     = x_0 - e = (x_0 - z) / (1 - t)
    Network output is reinterpreted as v_A := x_0 - P_t * e (asymmetric velocity).

    Recovery (paper Eq. 5 in JiT signs):
        v_hat = P_t v_A + (I - P_t)(v_A - z) / (1 - t)

    P_t = IDCT( diag(M_t) DCT(.) )       (orthogonal projection in DCT basis)
"""
import math
import torch
import torch.nn as nn

from util.blurring import apply_frequency_mask
from util.dct import build_dct_matrix, patchify_dct, unpatchify_idct
from util.hard_concrete import make_gate


# ----------------------------------------------------------------------------- #
# Frequency mask construction
# ----------------------------------------------------------------------------- #

def _radial_freq_squared(P: int, device=None) -> torch.Tensor:
    """Squared radial frequency index for each (i, j) in a P x P DCT block.
    Returns flat (P*P,) tensor with order (i * P + j) — matches util.dct
    flattening convention.
    """
    ii, jj = torch.meshgrid(
        torch.arange(P, device=device, dtype=torch.float32),
        torch.arange(P, device=device, dtype=torch.float32),
        indexing='ij',
    )
    return (ii ** 2 + jj ** 2).flatten()  # (P*P,)


def make_radial_power_mask(P: int, beta: float, r0: float,
                           shared_channels: bool = True) -> torch.Tensor:
    """Smooth radial power-law DCT profile for RET-S (round-11).

    Replaces RET-C's HARD isotropic low-pass band with a SMOOTH spectral aim
    matched to the natural-image power spectrum (~ f^{-beta}):

        r2 = i^2 + j^2   (same DCT-index radial units as _radial_freq_squared)
        M  = (1 + r2 / r0^2) ^ (-beta / 2)

    M(0)=1 at DC and decays smoothly toward the high-frequency corner, so the
    additive RET field xi = IDCT(M * white) carries a natural-image-like
    spectral shape instead of a brick-wall low-pass. r0 is the radial knee in
    the SAME units as `_radial_freq_squared` (DCT coefficient indices, i.e.
    sqrt of the i^2+j^2 grid), so a small r0 concentrates power at low freqs.

    Returns the SAME shape/convention as make_static_low_freq_mask:
        - shape (P*P,) if shared_channels  (replicated per channel by
          util.blurring.apply_frequency_mask)
        - shape (C*P*P,) is NOT produced here (RET only uses the shared path);
          callers needing per-channel can tile externally.
    """
    r2 = _radial_freq_squared(P)                         # (P*P,)
    M = (1.0 + r2 / (r0 ** 2)).pow(-beta / 2.0)          # (P*P,)
    if shared_channels:
        return M
    # Per-channel replication (kept for symmetry with make_static_low_freq_mask).
    return M.unsqueeze(0).expand(3, -1).reshape(-1).clone()


def make_static_low_freq_mask(P: int, C: int, num_low_freq_per_chan: int,
                               shared_channels: bool = True) -> torch.Tensor:
    """Static binary low-frequency DCT mask for V1.

    Selects the `num_low_freq_per_chan` lowest-radial-frequency positions in
    each P x P block. Returns:
        - shape (P*P,) if shared_channels  (replicated per channel by
          util.blurring.apply_frequency_mask)
        - shape (C*P*P,) if not shared
    """
    if num_low_freq_per_chan < 0 or num_low_freq_per_chan > P * P:
        raise ValueError(
            f"num_low_freq_per_chan={num_low_freq_per_chan} out of range [0, {P*P}]")

    radial_sq = _radial_freq_squared(P)
    sorted_idx = torch.argsort(radial_sq)
    keep_idx = sorted_idx[:num_low_freq_per_chan]

    mask_pp = torch.zeros(P * P)
    mask_pp[keep_idx] = 1.0

    if shared_channels:
        return mask_pp
    return mask_pp.unsqueeze(0).expand(C, -1).reshape(-1).clone()


def time_dependent_freq_mask(t: torch.Tensor, P: int, C: int,
                              min_rank_per_chan: int, max_rank_per_chan: int,
                              schedule: str = 'linear',
                              shared_channels: bool = True,
                              t_star: float = 0.9) -> torch.Tensor:
    """Time-dependent binary low-frequency mask for V2 / V3 / V4 / V7.

    JiT convention:  t=0 (noise) -> keep `min_rank_per_chan` low freqs.
                     t=1 (clean) -> keep `max_rank_per_chan` low freqs.

    Schedule controls how the cutoff grows with t:
        'linear'   : rank(t) = min + (max - min) * t                   (V2/V3/V4)
        'sqrt'     : rank(t) = min + (max - min) * sqrt(t)             (faster early)
        'square'   : rank(t) = min + (max - min) * t^2                 (slower early)
        'boundary' : rank(t) = min                       for t <= t_star,
                              min + (max-min)*(t-t_star)/(1-t_star)  for t > t_star.
                                                                      (V7)
                     Concentrates the rank ramp into the boundary
                     region [t_star, 1]. At t=1, rank = max, so the
                     orthogonal complement vanishes -> (1-t) blowup
                     in the recovery formula is multiplied by zero.

    Args:
        t: (B,) timesteps in [0, 1].
        t_star: cutoff for the 'boundary' schedule (default 0.9). Ignored otherwise.

    Returns:
        (B, P*P) if shared_channels, else (B, C*P*P).
    """
    B = t.size(0)
    device = t.device

    if schedule == 'linear':
        s = t
    elif schedule == 'sqrt':
        s = t.clamp_min(0).sqrt()
    elif schedule == 'square':
        s = t * t
    elif schedule == 'boundary':
        # Piecewise: 0 for t<=t_star, linear ramp to 1 over [t_star, 1].
        denom = max(1.0 - float(t_star), 1e-6)
        s = ((t - float(t_star)) / denom).clamp(min=0.0, max=1.0)
    else:
        raise ValueError(f"Unknown schedule: {schedule}")

    # rank_t[b] = number of low-freq positions to keep in channel for sample b
    rank_t = (min_rank_per_chan + (max_rank_per_chan - min_rank_per_chan) * s)
    rank_t = rank_t.round().clamp(0, P * P).long()  # (B,)

    # Per-position rank (0 = lowest freq, P*P-1 = highest)
    radial_sq = _radial_freq_squared(P, device=device)              # (P*P,)
    sorted_idx = torch.argsort(radial_sq)                           # (P*P,)
    pos_rank = torch.empty_like(sorted_idx)
    pos_rank[sorted_idx] = torch.arange(P * P, device=device)
    # pos_rank[k] gives radial rank of position k (smaller = lower freq)

    # Threshold: position k is kept if pos_rank[k] < rank_t[b]
    mask_pp = (pos_rank.unsqueeze(0) < rank_t.unsqueeze(1)).float()  # (B, P*P)

    if shared_channels:
        return mask_pp
    return mask_pp.unsqueeze(1).expand(B, C, P * P).reshape(B, C * P * P)


# ----------------------------------------------------------------------------- #
# AsymFlow recovery
# ----------------------------------------------------------------------------- #

def asymflow_recovery_v(v_A: torch.Tensor, z: torch.Tensor, t: torch.Tensor,
                        M_t: torch.Tensor, patch_size: int, dct_M: torch.Tensor,
                        in_chans: int, t_eps: float = 5e-2) -> torch.Tensor:
    """Convert asymmetric velocity prediction v_A to full velocity v_hat.

        v_hat = P_t v_A + (I - P_t)(v_A - z) / (1 - t)
              = P_t v_A + ((v_A - P_t v_A) - (z - P_t z)) / (1 - t)

    Args:
        v_A: (B, C, H, W) network output (interpreted as v_A)
        z:   (B, C, H, W) noisy input
        t:   broadcastable to (B, 1, 1, 1), in [0, 1] (JiT convention)
        M_t: (B, P*P) shared mask, or (B, C*P*P) per-channel mask
        patch_size, dct_M, in_chans: forwarded to util.blurring.apply_frequency_mask
        t_eps: clamp on (1-t) to avoid blowup near t=1

    Returns:
        v_hat: (B, C, H, W) full-velocity prediction
    """
    P_v_A = apply_frequency_mask(v_A, M_t, patch_size, dct_M, in_chans)
    P_z   = apply_frequency_mask(z,   M_t, patch_size, dct_M, in_chans)
    inv_alpha = 1.0 / (1 - t).clamp_min(t_eps)
    return P_v_A + ((v_A - P_v_A) - (z - P_z)) * inv_alpha


def asymflow_recovery_v_strict(v_A: torch.Tensor, z: torch.Tensor, t: torch.Tensor,
                                M_t: torch.Tensor, patch_size: int, dct_M: torch.Tensor,
                                in_chans: int, t_eps: float = 5e-2) -> torch.Tensor:
    """V4 (true-coupled-V3) recovery.

    Assumes the forward process is z = t * P_t x_0 + (1-t) * e (i.e., x_0 is blurred
    by the same projector P_t that AsymFlow uses for its subspace). Under this
    coupling, the complement of v is identically (-Q_t e), and Q_t z = (1-t) Q_t e,
    so Q_t v = -Q_t z / (1-t) is CLOSED-FORM in z — no network prediction needed in
    the complement.

        v_hat = P_t v_A  -  Q_t z / (1-t)
              = P_t v_A  -  (z - P_t z) / (1-t)

    Compared to asymflow_recovery_v this is strictly stronger: the complement is
    not affected by network noise / errors. The price is that the forward MUST
    use the same P_t (which is the V4/V3 setup).

    Args same as asymflow_recovery_v.
    """
    P_v_A = apply_frequency_mask(v_A, M_t, patch_size, dct_M, in_chans)
    P_z   = apply_frequency_mask(z,   M_t, patch_size, dct_M, in_chans)
    inv_alpha = 1.0 / (1 - t).clamp_min(t_eps)
    return P_v_A - (z - P_z) * inv_alpha


# ----------------------------------------------------------------------------- #
# Per-patch (V5) helpers — each patch has its own DCT mask.
# ----------------------------------------------------------------------------- #

def apply_frequency_mask_per_patch(x: torch.Tensor, M_per_patch: torch.Tensor,
                                    patch_size: int, dct_M: torch.Tensor,
                                    in_chans: int) -> torch.Tensor:
    """V5: apply a different DCT mask to each patch.

    Args:
        x: (B, C, H, W) image
        M_per_patch: (B, N, D_full) where N = (H/P)*(W/P), D_full = C*P*P.
                     Element (b, n, d) = 1 if DCT coef d of patch n in image b
                     is in the AsymFlow subspace, else 0.
        patch_size, dct_M, in_chans: standard.
    """
    coef = patchify_dct(x, patch_size, dct_M)            # (B, N, D_full)
    if M_per_patch.shape != coef.shape:
        raise ValueError(
            f"per-patch mask shape {tuple(M_per_patch.shape)} != coef shape "
            f"{tuple(coef.shape)}")
    masked = coef * M_per_patch
    return unpatchify_idct(masked, patch_size, in_chans, dct_M)


def asymflow_recovery_v_per_patch(v_A: torch.Tensor, z: torch.Tensor, t: torch.Tensor,
                                    M_per_patch: torch.Tensor, patch_size: int,
                                    dct_M: torch.Tensor, in_chans: int,
                                    t_eps: float = 5e-2) -> torch.Tensor:
    """V5 recovery: same formula as asymflow_recovery_v but with per-patch P.

        v_hat = P v_A + (I - P)(v_A - z) / (1 - t)
    where P projects each patch independently onto its own learned DCT subspace.
    """
    P_v_A = apply_frequency_mask_per_patch(v_A, M_per_patch, patch_size, dct_M, in_chans)
    P_z   = apply_frequency_mask_per_patch(z,   M_per_patch, patch_size, dct_M, in_chans)
    inv_alpha = 1.0 / (1 - t).clamp_min(t_eps)
    return P_v_A + ((v_A - P_v_A) - (z - P_z)) * inv_alpha


def project_subspace(x: torch.Tensor, M_t: torch.Tensor, patch_size: int,
                     dct_M: torch.Tensor, in_chans: int) -> torch.Tensor:
    """Convenience: P_t x in pixel space (= IDCT(M_t * DCT(x)))."""
    return apply_frequency_mask(x, M_t, patch_size, dct_M, in_chans)


# ----------------------------------------------------------------------------- #
# Logging helpers
# ----------------------------------------------------------------------------- #

def summarize_mask(M_t: torch.Tensor, P: int) -> dict:
    """Summarize a mask batch for logging (rank-0 only)."""
    with torch.no_grad():
        active = M_t.float().mean().item()                # fraction of frequencies active
        per_sample = M_t.view(M_t.size(0), -1).mean(dim=-1)
        return {
            'asymflow/M_active_frac': active,
            'asymflow/M_min_per_sample': per_sample.min().item(),
            'asymflow/M_max_per_sample': per_sample.max().item(),
        }


# ----------------------------------------------------------------------------- #
# V6: standalone AsymFlow gate (decoupled from input embedding).
# ----------------------------------------------------------------------------- #

def _sinusoidal_t_embed(t: torch.Tensor, dim: int, max_period: int = 10000) -> torch.Tensor:
    """Sinusoidal embedding of scalar t in [0,1] -> (B, dim).
    Same convention as model_jit.TimestepEmbedder / util.frequency_schedule.
    """
    half = dim // 2
    freqs = torch.exp(
        -math.log(max_period)
        * torch.arange(start=0, end=half, dtype=torch.float32, device=t.device) / half
    )
    args = t[:, None].float() * freqs[None]
    emb = torch.cat([torch.cos(args), torch.sin(args)], dim=-1)
    if dim % 2:
        emb = torch.cat([emb, torch.zeros_like(emb[:, :1])], dim=-1)
    return emb


class AsymFlowGate(nn.Module):
    """Standalone per-patch hard-concrete gate for V6.

    Decoupled from the JiT input embedding (which keeps using
    BottleneckPatchEmbed). The gate sees z_t and t, outputs a per-patch binary-
    ish mask in DCT space, used ONLY as the AsymFlow projection P_per_patch.

    Forward:
        z (B, C, H, W),  t_scalar (B,)
        -> mask (B, N, D_full)  with D_full = C*P*P, N = (H/P)*(W/P)
           rate (scalar):  mean of expected_l0 (the L0 proxy used by the
                           Lagrangian dual-ascent in the engine)

    Init:
        gate_bias_init > 0 keeps mask ~ 1 initially so the denoise loss can
        teach the network before the Lagrangian rate constraint kicks in.
    """
    def __init__(self, patch_size: int, in_chans: int = 3,
                 t_emb_dim: int = 256, hidden: int = 256,
                 gate_mode: str = 'sigmoid', gate_bias_init: float = 2.0):
        super().__init__()
        self.P = patch_size
        self.C = in_chans
        self.D = in_chans * patch_size ** 2
        self.t_emb_dim = t_emb_dim
        self.gate_bias_init = gate_bias_init

        # DCT basis (orthonormal)
        self.register_buffer('dct_M', build_dct_matrix(patch_size), persistent=False)

        # Per-patch LayerNorm on the D-dim coefficient vector
        self.coef_norm = nn.LayerNorm(self.D)

        # Gate MLP: (normed DCT coefs, t_emb) -> logits per coefficient
        self.gate_mlp = nn.Sequential(
            nn.Linear(self.D + t_emb_dim, hidden),
            nn.SiLU(),
            nn.Linear(hidden, self.D),
        )
        # Zero last-layer weight + positive bias -> uniform near-1 mask at init.
        nn.init.zeros_(self.gate_mlp[-1].weight)
        nn.init.constant_(self.gate_mlp[-1].bias, gate_bias_init)

        self.gate = make_gate(gate_mode)

    def forward(self, z: torch.Tensor, t_scalar: torch.Tensor):
        """z: (B, C, H, W); t_scalar: (B,) in [0,1].
        Returns (mask: (B, N, D_full), rate: scalar tensor)."""
        coef = patchify_dct(z, self.P, self.dct_M)            # (B, N, D)
        coef_n = self.coef_norm(coef)                         # per-patch LN
        N = coef_n.shape[1]

        t_emb = _sinusoidal_t_embed(t_scalar, self.t_emb_dim)  # (B, t_emb_dim)
        t_feat = t_emb.unsqueeze(1).expand(-1, N, -1)         # (B, N, t_emb_dim)

        gate_in = torch.cat([coef_n, t_feat], dim=-1)         # (B, N, D + t_emb_dim)
        logits = self.gate_mlp(gate_in)                       # (B, N, D)
        mask, expected_l0 = self.gate(logits)
        rate = expected_l0.mean()
        return mask, rate
