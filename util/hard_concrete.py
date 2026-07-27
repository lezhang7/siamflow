"""
Differentiable gating modules for DCT coefficient masking.

Two variants are exported:
- SigmoidGate (default, recommended): a smooth sigmoid gate with L1 rate.
    mask = sigmoid((log_alpha + optional_noise) / beta)  in (0, 1)
    rate = E[mask]
  No clamping, no dead zone — gradients always flow, so the gate cannot
  collapse to an irrecoverable zero state.

- HardConcreteGate (Louizos, Welling, Kingma 2018): Concrete distribution
  stretched through [gamma, zeta] then clamped to [0, 1]. Produces exact zeros
  (good for true L0), but vulnerable to clamp-induced gradient death under
  aggressive rate penalties. Kept for ablation.
"""
import math
import torch
import torch.nn as nn


class SigmoidGate(nn.Module):
    """Smooth sigmoid gate. Always differentiable."""
    def __init__(self, beta: float = 1.0, noise_scale: float = 0.0):
        super().__init__()
        self.beta = beta
        # Optional logistic noise for stochastic regularization; 0 means deterministic.
        self.noise_scale = noise_scale

    def forward(self, log_alpha: torch.Tensor):
        if self.training and self.noise_scale > 0:
            u = torch.rand_like(log_alpha).clamp(1e-6, 1.0 - 1e-6)
            log_u = torch.log(u) - torch.log1p(-u)
            mask = torch.sigmoid((log_alpha + self.noise_scale * log_u) / self.beta)
        else:
            mask = torch.sigmoid(log_alpha / self.beta)
        # rate proxy: expected fraction of information flowing through each gate.
        rate = mask
        return mask, rate


class HardConcreteGate(nn.Module):
    """Louizos 2018 stretched Concrete, producing exact zeros via clamp."""
    def __init__(self, beta: float = 2.0 / 3.0, gamma: float = -0.1, zeta: float = 1.1,
                 eps: float = 1e-6):
        super().__init__()
        self.beta = beta
        self.gamma = gamma
        self.zeta = zeta
        self.eps = eps
        self._shift = beta * math.log(-gamma / zeta)

    def forward(self, log_alpha: torch.Tensor):
        if self.training:
            u = torch.rand_like(log_alpha).clamp(self.eps, 1.0 - self.eps)
            s = torch.sigmoid((log_alpha + torch.log(u) - torch.log1p(-u)) / self.beta)
        else:
            s = torch.sigmoid(log_alpha / self.beta)
        s_stretched = s * (self.zeta - self.gamma) + self.gamma
        mask = s_stretched.clamp(0.0, 1.0)
        expected_l0 = torch.sigmoid(log_alpha - self._shift)  # P(mask > 0)
        return mask, expected_l0


def make_gate(mode: str = 'sigmoid', **kwargs):
    mode = mode.lower()
    if mode == 'sigmoid':
        return SigmoidGate(**kwargs)
    if mode in ('hard_concrete', 'hc'):
        return HardConcreteGate(**kwargs)
    raise ValueError(f"Unknown gate mode: {mode}")


class LagrangianRateController:
    """Dual-ascent controller that drives E[rate] toward a target.

    Update:
        lambda <- clip(lambda + lr * (rate - target), 0, lambda_max)

    Supports a warmup window during which lambda is pinned to 0, letting the
    denoise loss teach the gate before the rate penalty kicks in.
    """
    def __init__(self, target: float = 0.5, lam_init: float = 0.0, lam_lr: float = 0.01,
                 lam_max: float = 10.0, warmup_iters: int = 0):
        self.target = target
        self.lam = lam_init
        self.lr = lam_lr
        self.lam_max = lam_max
        self.warmup_iters = warmup_iters
        self.step_count = 0

    @property
    def in_warmup(self) -> bool:
        return self.step_count < self.warmup_iters

    def effective_lambda(self) -> float:
        """Lambda actually applied to the loss this step (0 during warmup)."""
        return 0.0 if self.in_warmup else self.lam

    def step(self, rate_value: float) -> float:
        self.step_count += 1
        if not self.in_warmup:
            self.lam = max(0.0, min(self.lam_max, self.lam + self.lr * (rate_value - self.target)))
        return self.lam

    def state_dict(self):
        return {
            'lam': self.lam, 'target': self.target, 'lr': self.lr,
            'lam_max': self.lam_max, 'warmup_iters': self.warmup_iters,
            'step_count': self.step_count,
        }

    def load_state_dict(self, state):
        self.lam = state['lam']
        self.target = state['target']
        self.lr = state['lr']
        self.lam_max = state['lam_max']
        self.warmup_iters = state.get('warmup_iters', 0)
        self.step_count = state.get('step_count', 0)


class EqualityLagrangianRateController(LagrangianRateController):
    """Two-sided dual-ascent that drives E[rate] to EQUAL the target.

    Update:
        lambda <- clip(lambda + lr * (rate - target), -lam_max, lam_max)

    Same shape as LagrangianRateController but lambda can go negative, so:
      - rate > target  ->  lambda increases (positive)  -> penalty pulls mask down
      - rate < target  ->  lambda decreases (negative)  -> NEGATIVE penalty rewards
                                                            mask non-zero, pushes up

    Used by AsymFlow V6, where a one-sided constraint lets the gate collapse to
    zero (zero is "sparser than target", so one-sided says "fine").
    """
    def step(self, rate_value: float) -> float:
        self.step_count += 1
        if not self.in_warmup:
            self.lam = max(-self.lam_max,
                           min(self.lam_max,
                               self.lam + self.lr * (rate_value - self.target)))
        return self.lam
