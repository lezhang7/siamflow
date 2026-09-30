"""Alignment heads used by the SiamFlow and adapted SRA training recipes."""
import torch
from torch import nn
from torch.nn import functional as F
from model_jit import TimestepEmbedder


class AlignmentHead(nn.Module):
    def __init__(self, width, grid_size, conv=False, standardize=False):
        super().__init__()
        self.conv = conv
        self.standardize = standardize
        self.grid_size = grid_size
        if conv:
            self.proj_conv1 = nn.Conv2d(width, width, 1)
            self.proj_conv2 = nn.Conv2d(width, width, 3, padding=1)
            self.proj_ln = nn.LayerNorm(width)
        else:
            self.projector = nn.Sequential(nn.Linear(width, width), nn.GELU(),
                                           nn.Linear(width, width), nn.LayerNorm(width))
        self.t_embedder = TimestepEmbedder(256)
        self.predictor = nn.Sequential(nn.Linear(width + 512, width), nn.GELU(),
            nn.Linear(width, width), nn.GELU(), nn.Linear(width, width))

    def project(self, features):
        if self.conv:
            b, n, d = features.shape
            g = self.grid_size
            if n != g * g:
                raise ValueError('Projector requires a square patch grid')
            x = features.reshape(b, g, g, d).permute(0, 3, 1, 2)
            x = self.proj_conv2(F.gelu(self.proj_conv1(x)))
            p = self.proj_ln(x.permute(0, 2, 3, 1).reshape(b, n, -1))
        else:
            p = self.projector(features)
        if self.standardize:
            p = p.float()
            p = (p - p.mean(dim=1, keepdim=True)) / p.std(dim=1, keepdim=True).clamp_min(1e-4)
        return p

    def predict(self, projection, student_time, teacher_time):
        t = torch.cat([self.t_embedder(student_time), self.t_embedder(teacher_time)], dim=-1)
        return self.predictor(torch.cat([projection, t[:, None].expand(-1, projection.size(1), -1)], dim=-1))


def alignment_loss(student, teacher):
    q = F.normalize(student, dim=-1, eps=1e-6)
    p = F.normalize(teacher.detach(), dim=-1, eps=1e-6)
    return -(q * p).sum(dim=-1).mean()


def variance_loss(projection):
    std = (projection.reshape(-1, projection.size(-1)).var(dim=0) + 1e-4).sqrt()
    return F.relu(1. - std).mean()
