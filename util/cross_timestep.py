"""Cross-timestep self-supervised consistency for JiT.

Design (2026-05-21):
    Given x_0 and class y, sample two timesteps t_s and t_t with INDEPENDENT
    noise eps_s, eps_t. In JiT's convention z = t * x_0 + (1 - t) * eps, a
    HIGHER t means CLEANER signal — so the teacher uses t_t > t_s.

    The backbone's intermediate features at the cleaner t_t are the alignment
    target for the student's features at the noisier t_s. The predictor is
    explicitly conditioned on (t_s, t_t) so the encoder is not forced to
    encode the timestep in its features. Independent noise rules out a
    "linear interpolation" shortcut: the only signal shared across the two
    views is x_0 itself, so the encoder must extract x_0-content to satisfy
    the alignment.

    Anti-collapse:
      - SimSiam-style stop-grad on the teacher branch (handled by no_grad in
        the engine wrapping the teacher forward).
      - VICReg-style variance regularizer on the student projection so that
        each projection dim retains nontrivial std across the batch. This
        replaces EMA / contrastive negatives.

References:
    SimSiam: Chen & He, 2021. Predictor + stop-grad asymmetry.
    VICReg:  Bardes et al., 2022. Variance term γ - std(p_d) +.
"""

import torch
import torch.nn as nn
import torch.nn.functional as F

from model_jit import TimestepEmbedder


class CrossTimestepHead(nn.Module):
    """Projector (shared, applied to both views) + timestep-conditioned predictor
    (applied only to the student view).

    Args:
        embed_dim:    backbone hidden size at the alignment layer.
        proj_dim:     SSL projection dimensionality (output of projector).
        proj_hidden:  projector MLP hidden width.
        pred_hidden:  predictor MLP hidden width.
        t_emb_dim:    sinusoidal+MLP timestep embedding dimensionality used by
                      the predictor (independent from JiT's main t embedder).
    """

    def __init__(self, embed_dim, proj_dim, proj_hidden, pred_hidden, t_emb_dim=256,
                 conv_proj=False, spatial_norm=False, grid_size=None,
                 conv_kernel=3, no_predictor=False, shuffle_tokens=False,
                 snorm_mode='full'):
        super().__init__()
        # Projector ends with LayerNorm to bound output magnitude. Without this,
        # the projector weights drift freely under cosine-only alignment (cosine
        # is scale-invariant) and VICReg becomes inactive (one-sided ReLU(γ-std)
        # turns off the moment std > γ). The trailing LN is the standard
        # SimSiam/BYOL trick — they use BN, but LN plays the same role for
        # transformers + bf16 autocast and doesn't depend on batch size.
        #
        # iREPA fix (Path C): when conv_proj=True the projector is a SPATIAL conv
        # (1x1 -> GELU -> 3x3) instead of a per-token MLP, so the alignment target
        # preserves the patch-grid spatial structure that iREPA found drives REPA
        # (probe |r|=0.26 vs spatial |r|>0.85). spatial_norm normalizes each channel
        # across the N spatial tokens (per sample) before alignment — emphasizing
        # spatial structure over per-token magnitude. Both ride the SAME FM forward
        # and touch only the auxiliary head, never the velocity path.
        self.conv_proj = conv_proj
        self.spatial_norm = spatial_norm
        self.grid_size = grid_size
        # snorm_mode decomposes what spatial_norm does, so that "it works" can be
        # attributed to one of the things it changes instead of all of them at once.
        # Standardizing per channel across the N tokens does three things together:
        # it subtracts each channel's spatial mean, it rescales each channel
        # separately, and by rescaling channels differently it rotates the target.
        #   full        both, i.e. the behaviour every published run of this project used
        #   scale       per-channel divide only, no centring
        #   center      per-channel subtract only, no rescale
        #   globalscale one scalar divisor for the whole map, so the scale changes and
        #               the per-channel geometry does not
        assert snorm_mode in ('full', 'scale', 'center', 'globalscale'), snorm_mode
        self.snorm_mode = snorm_mode
        # SPATIAL-LOCALITY CONTROL (Path C falsifier): when shuffle_tokens=True,
        # project() applies a FIXED random permutation of the N spatial tokens BEFORE
        # the conv projector. The SAME permutation is used for the student and the
        # teacher view (both go through this one project()), so the per-token
        # alignment correspondence is preserved bit-for-bit — only the conv's 3x3
        # spatial neighborhoods are scrambled (spatial locality destroyed, conv
        # parameter count unchanged). The permutation is generated ONCE here with a
        # fixed seed and registered as a buffer, so it is identical across every step
        # and across both views, and travels with the checkpoint. When OFF this whole
        # path is a strict no-op (guarded by `if self.shuffle_tokens` in project()).
        self.shuffle_tokens = shuffle_tokens
        if shuffle_tokens:
            assert grid_size is not None, "shuffle_tokens requires grid_size (sqrt of #patch tokens)"
            n_tokens = grid_size * grid_size
            g = torch.Generator().manual_seed(0)
            self.register_buffer('token_perm', torch.randperm(n_tokens, generator=g),
                                 persistent=True)
        if conv_proj:
            assert grid_size is not None, "conv_proj requires grid_size (sqrt of #patch tokens)"
            self.proj_conv1 = nn.Conv2d(embed_dim, proj_hidden, kernel_size=1)
            self.proj_conv2 = nn.Conv2d(proj_hidden, proj_dim, kernel_size=conv_kernel,
                                        padding=conv_kernel // 2)
            self.proj_ln = nn.LayerNorm(proj_dim)
            self.projector = None
        else:
            self.projector = nn.Sequential(
                nn.Linear(embed_dim, proj_hidden),
                nn.GELU(),
                nn.Linear(proj_hidden, proj_dim),
                nn.LayerNorm(proj_dim),
            )

        # no_predictor (SimSiam "remove the predictor" ablation): when True, predict()
        # returns the student projection unchanged so the loss aligns p_s directly to
        # the stop-grad teacher projection p_t. The timestep-conditioned predictor MLP
        # below is then unused (still built for checkpoint shape compatibility).
        self.no_predictor = no_predictor
        self.t_embedder = TimestepEmbedder(t_emb_dim)
        in_dim = proj_dim + 2 * t_emb_dim
        self.predictor = nn.Sequential(
            nn.Linear(in_dim, pred_hidden),
            nn.GELU(),
            nn.Linear(pred_hidden, pred_hidden),
            nn.GELU(),
            nn.Linear(pred_hidden, proj_dim),
        )

    def project(self, feat):
        """feat: (B, N, D) -> (B, N, P)."""
        if self.shuffle_tokens:
            # Reorder the N spatial tokens by the FIXED permutation BEFORE the conv
            # grid reshape. Same perm for student and teacher (one project() for
            # both) -> token-wise alignment correspondence preserved; conv 3x3
            # neighborhoods scrambled. No-op when shuffle_tokens is False.
            feat = feat[:, self.token_perm, :]
        if self.conv_proj:
            B, N, D = feat.shape
            G = self.grid_size
            assert N == G * G, f"conv_proj expects N=={G*G} patch tokens, got {N}"
            x = feat.reshape(B, G, G, D).permute(0, 3, 1, 2)            # (B, D, G, G)
            x = self.proj_conv2(F.gelu(self.proj_conv1(x)))             # (B, P, G, G)
            x = x.permute(0, 2, 3, 1).reshape(B, N, -1)                 # (B, N, P)
            p = self.proj_ln(x)
        else:
            p = self.projector(feat)
        if self.spatial_norm:
            # normalize each channel across the N spatial tokens (per sample).
            # std is clamped (and computed in fp32) so a near-constant channel cannot
            # blow up the alignment target regardless of upstream dtype.
            p = p.float()
            if self.snorm_mode == 'globalscale':
                # one scalar per sample over (N, C): changes the magnitude and leaves
                # the relative geometry of the channels untouched.
                std = p.reshape(p.size(0), -1).std(dim=1).clamp_min(1e-4)
                p = p / std.view(-1, 1, 1)
            else:
                mean = p.mean(dim=1, keepdim=True)
                std = p.std(dim=1, keepdim=True).clamp_min(1e-4)
                if self.snorm_mode == 'full':
                    p = (p - mean) / std
                elif self.snorm_mode == 'scale':
                    p = p / std
                else:                                    # 'center'
                    p = p - mean
        return p

    def predict(self, p_s, t_s_scalar, t_t_scalar):
        """p_s: (B, N, P); t_*: (B,). Returns (B, N, P) student->teacher prediction."""
        if self.no_predictor:
            # SimSiam ablation: no predictor — align the student projection directly
            # to the stop-grad teacher projection (timestep conditioning is dropped).
            return p_s
        t_s_emb = self.t_embedder(t_s_scalar)                        # (B, T)
        t_t_emb = self.t_embedder(t_t_scalar)                        # (B, T)
        t_emb = torch.cat([t_s_emb, t_t_emb], dim=-1)                # (B, 2T)
        t_emb = t_emb.unsqueeze(1).expand(-1, p_s.size(1), -1)       # (B, N, 2T)
        x = torch.cat([p_s, t_emb], dim=-1)                          # (B, N, P + 2T)
        return self.predictor(x)


def cross_timestep_alignment_loss(q_s, p_t, sample_mask=None, grad_unscale=False):
    """Per-token negative cosine similarity between predictor output q_s and
    (stop-grad) teacher projection p_t.

    The .detach() on p_t is belt-and-suspenders — the engine already wraps the
    teacher forward in no_grad, so p_t carries no graph either way.

    sample_mask: (B,) bool or None. When given, only those ROWS contribute, and the
    result is their MEAN (not a sum over the batch) — so the per-contributing-row
    gradient scale is the same as in the unmasked case and the caller's loss weight
    keeps its meaning. Used by the i.i.d.-pair timestep modes, which draw t_s and t_t
    from the SAME p(t) and then keep only the rows ordered the wanted way.
    None -> identical to the original unmasked behaviour.

    grad_unscale: removes the 1/||q_s|| factor from this term's gradient, so that its
    effective weight is the coefficient in front of it rather than that coefficient
    divided by the projection scale. Implemented by multiplying each token's loss by
    its own DETACHED ||q_s||.

    Why multiplying and not normalizing q_s: a cosine is degree-0 homogeneous in q_s,
    so its gradient is necessarily degree -1 homogeneous, and dividing q_s by a
    detached scalar c leaves ||dL/dq_s|| at sin(theta)/||q_s|| unchanged — the chain
    rule puts the 1/c straight back. Multiplying the loss by detached ||q_s|| is what
    actually cancels the factor and leaves ||dL/dq_s|| = sin(theta).
    """
    q = F.normalize(q_s, dim=-1, eps=1e-6)
    t = F.normalize(p_t.detach(), dim=-1, eps=1e-6)
    per_token = -(q * t).sum(dim=-1)                       # (B, N)
    if grad_unscale:
        per_token = per_token * q_s.detach().norm(dim=-1)  # (B, N), scale-free gradient
    if sample_mask is None:
        return per_token.mean()
    m = sample_mask.to(per_token.dtype)                    # (B,)
    return (per_token.mean(dim=1) * m).sum() / m.sum().clamp_min(1.0)


def vicreg_variance_loss(features, gamma=1.0, eps=1e-4):
    """VICReg variance term. Penalizes any projection dim whose batch std < gamma.

    features: (B, N, D) — flattened to (B*N, D); per-dim std is taken across
    all tokens in the batch. Prevents constant / dimensional collapse without
    needing an EMA teacher or contrastive negatives.
    """
    x = features.reshape(-1, features.size(-1))
    std = torch.sqrt(x.var(dim=0) + eps)                             # (D,)
    return F.relu(gamma - std).mean()


def vicreg_perslot_loss(features, gamma=1.0, eps=1e-4):
    """Per-SLOT VICReg variance for a few global tokens (B, M, D).

    Unlike vicreg_variance_loss (which flattens B,M together and so HIDES the
    collapse of an individual slot when other slots vary), this takes the std
    ACROSS THE BATCH (dim=0) PER (slot, dim), i.e. it forces every one of the M
    global-token slots to vary across images. Essential for cls/register SSL with
    small M, where the cheapest cosine minimizer is "every image -> the same
    constant register" (cosine=1 across views, zero image content) — exactly what
    the pooled version cannot see.
    """
    std = torch.sqrt(features.var(dim=0) + eps)                      # (M, D)
    return F.relu(gamma - std).mean()


def offdiag_decorr_loss(feat, proj, sigma_floor=0.1):
    """Off-diagonal-only decorrelation (Barlow-Twins style) on a FIXED random
    projection of the backbone feature (XTS-Decorr, 2026-05-31).

    feat: (B, N, D) backbone student feature at the align layer.
    proj: (D, Pd) FIXED (frozen, non-learnable) random projection buffer.

    Rationale (from the redesign workflow): computing decorrelation on a *learnable*
    projection is rotation-free — a high-capacity projector ending in LayerNorm can
    diagonalize its own output covariance without pressuring the backbone. Projecting
    through a FIXED random matrix makes the term bite the backbone feature itself,
    raising its effective rank (counters score over-smoothing). Off-diagonal ONLY:
    the diagonal (per-dim variance/scale) is left to cosine + VICReg, so this adds no
    magnitude channel to inflate. sigma is floored at sigma_floor (NOT eps) so a
    low-variance dim cannot create a 1/sigma gradient singularity (the TMC failure).
    Correlations live in [-1, 1] so the term is bounded — it cannot diverge.
    """
    x = feat.reshape(-1, feat.size(-1)).float()                      # (M, D)
    z = x @ proj.to(x.dtype)                                         # (M, Pd)
    z = z - z.mean(dim=0, keepdim=True)
    std = z.std(dim=0, keepdim=True).clamp_min(sigma_floor)
    z = z / std
    m = z.size(0)
    c = (z.t() @ z) / m                                              # (Pd, Pd) correlation
    pd = c.size(0)
    off_sq = (c ** 2).sum() - (torch.diagonal(c) ** 2).sum()         # off-diagonal only
    return off_sq / pd
