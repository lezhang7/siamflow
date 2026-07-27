"""Representation-Conditioned Flow Matching for JiT (method ①).

Motivation (2026-05-29):
    Cross-timestep cosine alignment plateaued at ~10% linear probe because the
    SSL signal was a "free-floating" feature-matching term with no inter-sample
    pressure and no functional consequence. Here the representation is instead
    made FUNCTIONALLY NECESSARY for the generative task itself.

    Mechanism:
        view A (cleaner t_a): backbone forward -> mean-pool align-layer feature
                              -> bottleneck -> global representation r.
        view B (noisier t_b): backbone forward CONDITIONED on r (r is added into
                              the adaLN conditioning) -> predict velocity -> FM loss.

    FM loss on view B back-propagates THROUGH r into the encoder, so r is trained
    to carry exactly the semantic content of x that helps denoise an independent
    noisy view. Spatial detail is destroyed by the global mean-pool and the small
    bottleneck, and the two views use independent noise, so the only thing r can
    usefully encode is image content — not noise, not the specific pixels. This
    is the unified, "emergent-from-the-generative-trajectory" SSL the project
    wants: there is no separate λ_ssl term, only flow matching on a
    representation-conditioned model.

    Sampling: r-dropout (classifier-free style) trains an unconditional path with
    a learned null token. At sampling time we feed the null, so generation reduces
    to the ordinary class-conditional JiT path and FID tracks the baseline — the
    representation gain comes at ~zero generation cost.

Reference:
    RCG (Li et al., 2023) — representation-conditioned generation. Here the
    representation generator is the same backbone (self-contained, no external
    encoder), and r is used purely to shape the encoder, not (at test) to drive
    generation.
"""

import torch
import torch.nn as nn
import torch.nn.functional as F


class RepCondHead(nn.Module):
    """Encodes a pooled backbone feature into a bottlenecked representation r and
    projects r into the backbone's adaLN conditioning dimension.

    Args:
        embed_dim:      backbone hidden size at the alignment layer (feature dim).
        hidden_size:    backbone hidden size used by adaLN conditioning (cond dim).
        bottleneck_dim: dimensionality of the representation r (information
                        bottleneck; small => forces a semantic summary).
        noise_std:      Gaussian noise added to r during training (VIB-style
                        regularizer that further limits the channel capacity).
    """

    def __init__(self, embed_dim, hidden_size, bottleneck_dim=256, noise_std=0.3):
        super().__init__()
        self.bottleneck = nn.Sequential(
            nn.Linear(embed_dim, embed_dim),
            nn.GELU(),
            nn.Linear(embed_dim, bottleneck_dim),
            nn.LayerNorm(bottleneck_dim),
        )
        self.to_cond = nn.Linear(bottleneck_dim, hidden_size)
        # Learned null conditioning used for r-dropout (train) and sampling (test).
        self.null = nn.Parameter(torch.zeros(hidden_size))
        self.noise_std = noise_std
        self.bottleneck_dim = bottleneck_dim

    def encode(self, pooled_feat):
        """pooled_feat: (B, D) -> representation r: (B, bottleneck_dim)."""
        r = self.bottleneck(pooled_feat)
        if self.training and self.noise_std > 0:
            r = r + torch.randn_like(r) * self.noise_std
        return r

    def cond(self, r):
        """r: (B, bottleneck_dim) -> cond_vec: (B, hidden_size)."""
        return self.to_cond(r)

    def null_cond(self, batch_size):
        """Learned null conditioning, (B, hidden_size)."""
        return self.null.unsqueeze(0).expand(batch_size, -1)
