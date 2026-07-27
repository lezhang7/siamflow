"""DINO/SwAV-style prototype clustering SSL for JiT (method ②).

Motivation (2026-05-29):
    Cross-timestep cosine alignment hit a ~10% linear-probe ceiling. Root cause:
    the objective `L_FM + λ·neg_cos + λ·VICReg_var` has NO inter-sample term —
    it only asks the two noisy views of the SAME image to agree. VICReg variance
    is per-dimension across mixed tokens, so a representation can satisfy it while
    encoding only low-level structure (position / mean colour). Nothing forces
    different images to be distinguishable.

    This module replaces the cosine regression with a SwAV-style online clustering
    objective: teacher (cleaner timestep) features are assigned to K learnable
    prototypes via a balanced Sinkhorn-Knopp transport, and student (noisier
    timestep) features are trained to predict that assignment via cross-entropy.
    The balanced assignment is exactly the missing inter-sample pressure — it
    forces the representation to partition the dataset across the K prototypes,
    so the optimum REQUIRES discriminative, semantic features.

    Anti-collapse comes for free from the Sinkhorn marginal constraint (each
    prototype receives a uniform share of tokens) — no EMA, no contrastive
    negatives, no VICReg needed.

References:
    SwAV: Caron et al., 2020 (Sinkhorn online clustering, swapped prediction).
    DINO/iBOT: Caron et al. 2021 / Zhou et al. 2022 (patch-level prototypes).
"""

import torch
import torch.nn as nn
import torch.nn.functional as F


class PrototypeHead(nn.Module):
    """Projector MLP (-> LayerNorm -> L2-normalize) + a bank of K prototypes.

    forward(feat) returns cosine scores (B, N, K) = normalized_projection · C,
    where C are the (re-normalized each step) prototype vectors. Applied to BOTH
    the student and the teacher view (shared weights).

    Args:
        embed_dim:     backbone hidden size at the alignment layer.
        proj_dim:      projection dimensionality the prototypes live in.
        proj_hidden:   projector MLP hidden width.
        n_prototypes:  number of cluster prototypes K.
    """

    def __init__(self, embed_dim, proj_dim=256, proj_hidden=2048, n_prototypes=4096):
        super().__init__()
        self.projector = nn.Sequential(
            nn.Linear(embed_dim, proj_hidden),
            nn.GELU(),
            nn.Linear(proj_hidden, proj_hidden),
            nn.GELU(),
            nn.Linear(proj_hidden, proj_dim),
            nn.LayerNorm(proj_dim),
        )
        self.prototypes = nn.Linear(proj_dim, n_prototypes, bias=False)
        self.n_prototypes = n_prototypes

    def forward(self, feat):
        """feat: (B, N, D) -> scores (B, N, K)."""
        z = self.projector(feat)
        z = F.normalize(z, dim=-1, eps=1e-6)
        # Keep prototypes on the unit sphere (SwAV trick) so scores are cosines.
        with torch.no_grad():
            w = F.normalize(self.prototypes.weight.data.clone(), dim=-1, eps=1e-6)
            self.prototypes.weight.data.copy_(w)
        return self.prototypes(z)


@torch.no_grad()
def sinkhorn_knopp(scores, eps=0.05, n_iters=3):
    """Balanced soft assignment of tokens to prototypes (SwAV).

    scores: (M, K) cosine scores for M = B*N teacher tokens (local to this rank).
    Returns Q: (M, K) where each row is a probability distribution over
    prototypes, and the column (prototype) marginals are equalized — i.e. every
    prototype receives ~the same total mass across the batch. This equalization
    is the anti-collapse / inter-sample term.

    Computed in float32 under no_grad (teacher branch). Local-batch only; with
    B·N ≈ 32K tokens vs K ≈ 4K prototypes the marginal estimate is stable
    without cross-GPU all-reduce.
    """
    Q = torch.exp(scores.float() / eps).t()        # (K, M)
    Q /= Q.sum().clamp_min(1e-12)
    K, M = Q.shape
    for _ in range(n_iters):
        Q /= Q.sum(dim=1, keepdim=True).clamp_min(1e-12)
        Q /= K
        Q /= Q.sum(dim=0, keepdim=True).clamp_min(1e-12)
        Q /= M
    Q *= M                                          # columns now sum to 1 over rows
    return Q.t()                                    # (M, K), each row sums to 1


def swav_ce_loss(student_scores, teacher_codes, temp=0.1):
    """Cross-entropy between student prediction and (stop-grad) teacher codes.

    student_scores: (B, N, K) cosine scores for the student (noisier) view.
    teacher_codes:  (B, N, K) Sinkhorn soft assignment from the teacher view.
    temp:           student softmax temperature (SwAV default 0.1).
    """
    M, K = teacher_codes.size(0) * teacher_codes.size(1), teacher_codes.size(-1)
    log_p = F.log_softmax(student_scores.float().reshape(M, K) / temp, dim=-1)
    q = teacher_codes.reshape(M, K)
    return -(q * log_p).sum(dim=-1).mean()


@torch.no_grad()
def prototype_entropy(student_scores, temp=0.1):
    """Diagnostic: mean per-token entropy (nats) of the student softmax over
    prototypes. Healthy training sharpens this well below log(K); a value pinned
    at log(K) means the assignment is uniform (collapse / no learning)."""
    M = student_scores.size(0) * student_scores.size(1)
    p = F.softmax(student_scores.float().reshape(M, -1) / temp, dim=-1)
    return -(p * (p.clamp_min(1e-12)).log()).sum(dim=-1).mean()
