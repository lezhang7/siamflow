"""
Learnable frequency schedule M_phi(t) for frequency-progressive diffusion (iter 2).

At time t in [0, 1]:
    M_phi(t) in (0, 1)^D  controls how much of each DCT frequency is preserved
    in the forward process. t=0 is pure noise (typically small mask); t=1 is
    clean signal (typically near-all-pass mask).

Two optional soft priors:
- monotone_regularizer: penalize frequencies that "re-appear" as t decreases
- smoothness_regularizer: penalize abrupt changes in M with t
Both default to 0 weight in the vanilla iter 2 runs.
"""
import math
import torch
import torch.nn as nn


def _timestep_embedding(t: torch.Tensor, dim: int, max_period: int = 10000) -> torch.Tensor:
    """Sinusoidal timestep embedding (same convention as model_jit.TimestepEmbedder)."""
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


class FrequencyScheduleMLP(nn.Module):
    """t -> M_phi(t) in (0, 1)^D.

    Vanilla version: unconditional on data/class. Same schedule for every
    sample in the batch at the same t. Output is broadcast over all patches
    and, if per_channel=False, over channels.
    """
    def __init__(self, out_dim: int, t_emb_dim: int = 256, hidden: int = 256,
                 init_bias: float = 2.0):
        """
        out_dim:    dim of M_phi(t). Set to P*P for shared-across-channels mask,
                    or C*P*P for per-channel independent mask.
        t_emb_dim:  sinusoidal embedding size for t
        hidden:     MLP hidden size
        init_bias:  initial bias for the final Linear. Positive -> initial
                    M(t) ~= sigmoid(init_bias) close to 1 (clean/allow-all),
                    so at t=0 the model still sees a near-complete signal.
                    Schedule sparsifies only as training pushes it.
        """
        super().__init__()
        self.out_dim = out_dim
        self.t_emb_dim = t_emb_dim
        self.mlp = nn.Sequential(
            nn.Linear(t_emb_dim, hidden),
            nn.SiLU(),
            nn.Linear(hidden, hidden),
            nn.SiLU(),
            nn.Linear(hidden, out_dim),
        )
        # zero-init last weight + set bias to init_bias -> uniform starting mask
        nn.init.zeros_(self.mlp[-1].weight)
        nn.init.constant_(self.mlp[-1].bias, init_bias)

    def forward(self, t: torch.Tensor) -> torch.Tensor:
        """t: (B,) in [0, 1].  Returns M: (B, out_dim) in (0, 1)."""
        emb = _timestep_embedding(t, self.t_emb_dim)
        logits = self.mlp(emb)
        return torch.sigmoid(logits)


def monotone_regularizer(schedule: FrequencyScheduleMLP, num_samples: int = 16,
                         device=None) -> torch.Tensor:
    """Penalize non-monotone-increasing schedule: each frequency should be
    "unveiled" as t grows (M(t) monotone in t).

    We enforce this softly by sampling K ordered t values and summing
    ReLU(M(t_{i}) - M(t_{i+1})) for i in [0, K-1).
    """
    t = torch.linspace(1e-3, 1 - 1e-3, num_samples, device=device)
    M = schedule(t)                       # (K, D)
    diff = M[:-1] - M[1:]                 # (K-1, D)  positive where monotonicity is violated
    return torch.relu(diff).mean()


def smoothness_regularizer(schedule: FrequencyScheduleMLP, num_samples: int = 16,
                           device=None) -> torch.Tensor:
    """Penalize abrupt changes in M with respect to t.
    Sample K ordered t values and penalize sum of squared first differences.
    """
    t = torch.linspace(1e-3, 1 - 1e-3, num_samples, device=device)
    M = schedule(t)                       # (K, D)
    dM = M[1:] - M[:-1]                   # (K-1, D)
    return (dM ** 2).mean()


def summarize_schedule(schedule: FrequencyScheduleMLP, num_samples: int = 8,
                       device=None) -> dict:
    """Snapshot of the schedule for logging (no gradient).

    Returns per-t mean M value (a number from 0 to 1) at a few t values,
    plus overall mean / std.
    """
    with torch.no_grad():
        t = torch.linspace(0.0, 1.0, num_samples, device=device)
        M = schedule(t)                  # (K, D)
        out = {f'M@t={v:.2f}': M[i].mean().item() for i, v in enumerate(t.tolist())}
        out['M_mean_all'] = M.mean().item()
        out['M_std_over_t'] = M.mean(dim=-1).std().item()   # how much the overall-mean changes with t
        return out
