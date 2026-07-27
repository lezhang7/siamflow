"""Encoder-free FID regularizers for JiT (2026-05-29).

Two drop-in auxiliary losses that improve generative FID without any external
encoder, extra parameters, or a second forward pass. Both are added directly to
the standard flow-matching objective on the single student forward.

1. Dispersive Loss (Wang & He, 2025 — "Diffusion Models Need Dispersive Loss").
   An InfoNCE objective with the positive term removed: it only pushes the
   intermediate features of different samples in a batch APART. This counteracts
   the representation-collapse tendency of diffusion training and consistently
   improves DiT/SiT FID, with the largest gains early in training. No projection
   head — applied directly to a pooled intermediate hidden state.

2. Contrastive Flow Matching (Stoica et al., 2025 — "ΔFM").
   Augments FM so the predicted velocity for a sample is not only close to its
   own target but also FAR from other samples' target velocities. This makes the
   per-condition flows more separable / non-overlapping, improving FID and
   allowing fewer sampling steps. Implemented here as the simplified batch-
   derangement form: L = ‖v_pred - v_pos‖² - λ‖v_pred - v_neg‖².
"""

import math

import torch
import torch.nn.functional as F


def dispersive_loss(z, tau=0.5, metric='cosine'):
    """Dispersion of a batch of feature vectors (no positive pairs).

    z:      (B, D) pooled intermediate features.
    metric: 'cosine'  — repel by cosine similarity (scale-free; default).
            'l2'       — repel by raw squared Euclidean distance.
            'l2_norm'  — L2-normalize then squared Euclidean (bounded).
    tau:    temperature.

    Returns a scalar = mean over anchors of log-mean-exp of pairwise similarity
    (off-diagonal). Minimizing it spreads the batch features apart.
    """
    B = z.size(0)
    if B < 2:
        return z.new_zeros(())
    z = z.float()
    if metric == 'cosine':
        zn = F.normalize(z, dim=-1, eps=1e-6)
        logits = (zn @ zn.t()) / tau                    # (B, B), higher = more similar
    elif metric == 'l2':
        d2 = torch.cdist(z, z, p=2.0) ** 2
        logits = -d2 / tau                              # higher (less negative) = closer
    elif metric == 'l2_norm':
        zn = F.normalize(z, dim=-1, eps=1e-6)
        d2 = torch.cdist(zn, zn, p=2.0) ** 2
        logits = -d2 / tau
    else:
        raise ValueError(f"unknown dispersive metric {metric!r}")

    eye = torch.eye(B, device=z.device, dtype=torch.bool)
    off = logits.masked_fill(eye, float('-inf'))
    # log-mean-exp over the (B-1) off-diagonal entries per anchor.
    lme = torch.logsumexp(off, dim=1) - math.log(B - 1)
    return lme.mean()


def batch_derangement(batch_size, device):
    """A fixed-point-free permutation of [0, B): shift by a random k in [1, B-1].
    Used to pick a 'negative' sample (guaranteed != self) for contrastive FM."""
    if batch_size < 2:
        return torch.arange(batch_size, device=device)
    k = int(torch.randint(1, batch_size, (1,), device=device).item())
    return (torch.arange(batch_size, device=device) + k) % batch_size
