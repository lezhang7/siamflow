"""JiT training objectives with online or EMA alignment targets."""
import copy
import torch
from torch import nn
from torch.nn import functional as F
from alignment import AlignmentHead, alignment_loss, variance_loss


def resolve_teacher(method, teacher=None):
    if method not in ('siamflow', 'sra', 'selfflow'):
        raise ValueError(f'Unknown method: {method}')
    if teacher is None:
        return 'online' if method == 'siamflow' else 'ema'
    if teacher not in ('online', 'ema') or (method == 'selfflow' and teacher != 'ema'):
        raise ValueError(f'Unsupported teacher {teacher} for {method}')
    return teacher


class Denoiser(nn.Module):
    def __init__(self, net, method='siamflow', teacher=None):
        super().__init__()
        teacher = resolve_teacher(method, teacher)
        self.net = net
        self.method = method
        self.teacher_decay = .9999
        self.depth = len(net.blocks)
        width = net.hidden_size
        if method == 'selfflow':
            self.student_layer = max(1, round(.3 * self.depth))
            self.teacher_layer = min(self.depth, max(self.student_layer + 1, round(.7 * self.depth)))
            self.projector = nn.Sequential(nn.Linear(width, width), nn.SiLU(), nn.Linear(width, width))
            self.alignment_weight = .8
        else:
            # Main L/16 recipe; use the same depth ratios when changing backbone.
            self.student_layer = max(1, round(self.depth * (4 / 24 if method == 'siamflow' else .25)))
            self.teacher_layer = min(self.depth, round(self.depth * (.75 if method == 'siamflow' else 2 / 3)))
            self.head = AlignmentHead(width, net.input_size // net.patch_size,
                                      conv=method == 'siamflow', standardize=method == 'siamflow')
            self.alignment_weight = .5 if method == 'siamflow' else .2
        self.teacher_net = copy.deepcopy(net).requires_grad_(False) if teacher == 'ema' else None

    def sample_t(self, batch, device):
        return (torch.randn(batch, device=device) * .8 - .8).sigmoid()

    def forward(self, x, labels):
        dropped = torch.rand(labels.shape[0], device=labels.device) < .1
        labels = torch.where(dropped, self.net.num_classes, labels) if self.training else labels
        if self.method == 'selfflow':
            return self.forward_selfflow(x, labels)
        b = x.size(0)
        ts = self.sample_t(b, x.device)
        gap_cap = 1. if self.method == 'siamflow' else .2
        tt = ts + torch.rand(b, device=x.device) * torch.minimum(torch.full_like(ts, gap_cap), 1. - ts)
        t = ts[:, None, None, None]
        noise = torch.randn_like(x)
        z = t * x + (1. - t) * noise
        prediction, feat = self.net(z, ts, labels, capture_feat_layer=self.student_layer)
        denom = (1. - t).clamp_min(.05)
        target_velocity = (x - z) / denom
        predicted_velocity = (prediction - z) / denom
        fm = (target_velocity - predicted_velocity).square().mean()
        ps = self.head.project(feat)
        qs = self.head.predict(ps, ts, tt)
        teacher = self.net if self.teacher_net is None else self.teacher_net
        with torch.no_grad():
            et = torch.randn_like(x) if self.method == 'siamflow' else noise
            t = tt[:, None, None, None]
            _, ft = teacher(t * x + (1. - t) * et, tt, labels, capture_feat_layer=self.teacher_layer)
            pt = self.head.project(ft)
        rep = alignment_loss(qs, pt)
        var = variance_loss(ps) if self.method == 'siamflow' else fm.new_zeros(())
        loss = fm + self.alignment_weight * rep + var
        return loss, {'flow': fm.detach(), 'alignment': rep.detach(), 'variance': var.detach()}

    def forward_selfflow(self, x, labels):
        b = x.size(0)
        p = self.net.patch_size
        g = x.size(-1) // p
        t, s = self.sample_t(b, x.device), self.sample_t(b, x.device)
        mask = torch.rand(b, g * g, device=x.device) < .25
        tau = torch.where(mask, s[:, None], t[:, None])
        tau_image = tau.reshape(b, 1, g, g).repeat_interleave(p, 2).repeat_interleave(p, 3)
        noise = torch.randn_like(x)
        z = tau_image * x + (1. - tau_image) * noise
        clean = torch.maximum(t, s)
        tc = clean[:, None, None, None]
        prediction, feat = self.net(z, t, labels, capture_feat_layer=self.student_layer, t_tokens=tau)
        fm = ((x - prediction) / (1. - tau_image).clamp_min(.05)).square().mean()
        ps = self.projector(feat)
        self.teacher_net.eval()
        with torch.no_grad():
            _, pt = self.teacher_net(tc * x + (1. - tc) * noise, clean, labels,
                                     capture_feat_layer=self.teacher_layer)
        rep = (1. - F.cosine_similarity(ps.float(), pt.float(), dim=-1)).mean()
        return fm + self.alignment_weight * rep, {'flow': fm.detach(), 'alignment': rep.detach()}

    @torch.no_grad()
    def update_teacher(self):
        if self.teacher_net is not None:
            update_ema(self.teacher_net, self.net, self.teacher_decay)


@torch.no_grad()
def update_ema(target, source, decay=.9999):
    for tp, sp in zip(target.parameters(), source.parameters()):
        tp.mul_(decay).add_(sp, alpha=1. - decay)
    for tb, sb in zip(target.buffers(), source.buffers()):
        tb.copy_(sb)


@torch.no_grad()
def sample(net, labels, steps=50, cfg=2.4):
    """Heun solver with a final Euler step; CFG active for 0.1 < t < 1."""
    if steps < 1:
        raise ValueError('steps must be positive')
    z = torch.randn(len(labels), 3, net.input_size, net.input_size, device=labels.device)
    times = torch.linspace(0, 1, steps + 1, device=labels.device)

    def velocity(z, time):
        t = time.expand(len(labels))
        conditional, _ = net(z, t, labels)
        unconditional, _ = net(z, t, torch.full_like(labels, net.num_classes))
        scale = torch.where((time > .1) & (time < 1.), cfg, 1.)
        vc = (conditional - z) / (1. - time).clamp_min(.05)
        vu = (unconditional - z) / (1. - time).clamp_min(.05)
        return vu + scale * (vc - vu)

    for i in range(steps):
        dt = times[i + 1] - times[i]
        v = velocity(z, times[i])
        euler = z + dt * v
        z = euler if i == steps - 1 else z + .5 * dt * (v + velocity(euler, times[i + 1]))
    return z
