"""Linear-probe evaluation for JiT × cross-timestep SSL.

Pipeline (rank-aware, 8-GPU friendly):
  1. Load a Denoiser checkpoint (model + EMA params), swap in EMA weights.
  2. For every image in ImageNet train + val:
       - normalize to [-1, 1]
       - forward through `denoiser.net(x, t=eval_t, y=null_class, capture_feat_layer=L)`
         WITHOUT the SSL/FM path (we sidestep `Denoiser.forward`)
       - mean-pool the patch-token features at the alignment layer
  3. Concatenate features across ranks and train a single linear classifier
     on the concatenated train features (ImageNet 1000-way, frozen backbone).
  4. Report top-1 / top-5 on val.

Why this matches the design:
  - We freeze the backbone and probe at a SINGLE timestep (default t=1.0,
    fully clean under JiT's z = t·x + (1-t)·e). This is the standard SSL
    linear-probe protocol — generative models that learn good representations
    should produce features that linearly separate classes from clean inputs.
  - We use the null class (y = num_classes) so the class-conditional adaLN
    is consistent across all images and doesn't leak labels.
  - Features from the same align_layer used for SSL training give the cleanest
    answer to "did our SSL loss actually shape this layer's features".

Usage (single node 8 GPU):
  torchrun --standalone --nproc_per_node=8 eval_linear_probe.py \
    --checkpoint /path/to/JiT-B16-xts.../checkpoint-last.pth \
    --align_layer 6 --eval_t 1.0 \
    --data_path imagenet/ --output /path/to/save/probe_results.json
"""

import argparse
import json
import os
import time
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
import torch.distributed as dist
import torchvision.transforms as transforms
import torchvision.datasets as datasets

import util.misc as misc
from util.crop import center_crop_arr
from denoiser import Denoiser


def get_args():
    p = argparse.ArgumentParser('JiT cross-timestep linear probe')
    # Checkpoint + model architecture (must match training)
    p.add_argument('--checkpoint', required=True, help='Path to checkpoint-last.pth (or epoch-specific).')
    p.add_argument('--use_ema', action='store_true', default=True,
                   help='Probe EMA-1 weights (default; matches generation eval).')
    p.add_argument('--no_ema', dest='use_ema', action='store_false',
                   help='Probe raw (non-EMA) weights.')
    p.add_argument('--model', default='JiT-B/16')
    p.add_argument('--img_size', default=256, type=int)
    p.add_argument('--class_num', default=1000, type=int)
    p.add_argument('--attn_dropout', type=float, default=0.0)
    p.add_argument('--proj_dropout', type=float, default=0.0)
    p.add_argument('--P_mean', default=-0.8, type=float)
    p.add_argument('--P_std', default=0.8, type=float)
    p.add_argument('--noise_scale', default=1.0, type=float)
    p.add_argument('--t_eps', default=5e-2, type=float)
    p.add_argument('--label_drop_prob', default=0.1, type=float)
    p.add_argument('--ema_decay1', type=float, default=0.9999)
    p.add_argument('--ema_decay2', type=float, default=0.9996)
    p.add_argument('--sampling_method', default='heun')
    p.add_argument('--num_sampling_steps', default=50, type=int)
    p.add_argument('--cfg', default=1.0, type=float)
    p.add_argument('--interval_min', default=0.0, type=float)
    p.add_argument('--interval_max', default=1.0, type=float)
    # Cross-timestep flags (must match training so Denoiser instantiates the
    # same submodules — they're not used for probe forward but the checkpoint
    # contains their weights). Defaults match v0; override if the ckpt was
    # trained with a different config.
    p.add_argument('--use_cross_timestep', action='store_true', default=True)
    p.add_argument('--no_cross_timestep', dest='use_cross_timestep', action='store_false')
    p.add_argument('--cross_timestep_align_layer', type=int, default=6)
    p.add_argument('--cross_timestep_align_layer_teacher', type=int, default=0)
    p.add_argument('--cross_timestep_lambda_ssl', type=float, default=0.5)
    p.add_argument('--cross_timestep_lambda_var', type=float, default=1.0)
    p.add_argument('--cross_timestep_var_gamma', type=float, default=1.0)
    p.add_argument('--cross_timestep_proj_dim', type=int, default=0)
    p.add_argument('--cross_timestep_proj_hidden', type=int, default=0)
    p.add_argument('--cross_timestep_pred_hidden', type=int, default=0)
    p.add_argument('--cross_timestep_shared_noise', action='store_true')
    p.add_argument('--cross_timestep_t_gap_max', type=float, default=1.0)
    p.add_argument('--cross_timestep_use_ema_teacher', action='store_true')
    p.add_argument('--cross_timestep_ema_decay', type=float, default=0.9999)
    # Path B/C head flags — MUST be present so a strict state_dict load of a Path-C
    # (iREPA conv-projector) checkpoint matches: Denoiser builds proj_conv1/proj_conv2/
    # proj_ln (conv) vs projector (MLP) based on these. Names/defaults mirror main_jit.py.
    p.add_argument('--cross_timestep_align_layers', type=str, default='')
    p.add_argument('--cross_timestep_align_layers_teacher', type=str, default='')
    p.add_argument('--cross_timestep_conv_proj', action='store_true')
    p.add_argument('--cross_timestep_spatial_norm', action='store_true')
    p.add_argument('--cross_timestep_conv_kernel', type=int, default=3)
    p.add_argument('--cross_timestep_no_predictor', action='store_true')
    p.add_argument('--cross_timestep_shuffle_tokens', action='store_true')
    # Probe-specific
    p.add_argument('--align_layer', type=int, default=6,
                   help='Layer to probe. Defaults to the SSL align layer; pass a different '
                        'value to probe a different layer for ablation.')
    p.add_argument('--eval_t', type=float, default=1.0,
                   help='Timestep at which to extract features. 1.0 = clean (z = x). '
                        'Use ~0.95 if you observe instability at exactly 1.0.')
    p.add_argument('--data_path', default='./data/imagenet')
    p.add_argument('--feat_batch_size', type=int, default=128, help='Batch size for feature extraction')
    p.add_argument('--probe_batch_size', type=int, default=4096, help='Batch size for linear classifier training')
    p.add_argument('--probe_epochs', type=int, default=10)
    p.add_argument('--probe_lr', type=float, default=1e-3)
    p.add_argument('--probe_weight_decay', type=float, default=0.0)
    p.add_argument('--num_workers', type=int, default=12)
    p.add_argument('--output', required=True, help='Path to write probe_results.json')
    p.add_argument('--seed', type=int, default=0)
    # Distributed
    p.add_argument('--world_size', default=1, type=int)
    p.add_argument('--local_rank', default=-1, type=int)
    p.add_argument('--dist_on_itp', action='store_true')
    p.add_argument('--dist_url', default='env://')
    return p.parse_args()


# ----------------------------------------------------------------------------
# Feature extraction
# ----------------------------------------------------------------------------

@torch.no_grad()
def extract_features(net, loader, args, device, split_name):
    """Run frozen net over `loader`, capture mean-pooled patch features at align layer.

    Returns (feats, labels) on each rank. We do NOT all-gather here — train the
    linear classifier in distributed fashion using the rank-local shards.
    """
    net.eval()
    feats_chunks = []
    labels_chunks = []
    null_class = args.class_num
    t_value = args.eval_t

    rank = misc.get_rank()
    if rank == 0:
        print(f"[probe] extracting {split_name}: {len(loader)} batches × bs={args.feat_batch_size}")

    t0 = time.time()
    for step, (x, y) in enumerate(loader):
        x = x.to(device, non_blocking=True).to(torch.float32).div_(255)
        x = x * 2.0 - 1.0
        bsz = x.size(0)
        t = torch.full((bsz,), t_value, device=device, dtype=torch.float32)
        # Construct z at the requested t. With JiT convention z = t*x + (1-t)*e.
        # At t=1.0 this is exactly x; at t<1 we add some noise consistent with
        # how training sees inputs.
        if t_value >= 1.0 - 1e-6:
            z = x
        else:
            eps = torch.randn_like(x) * args.noise_scale
            z = t.view(-1, 1, 1, 1) * x + (1 - t.view(-1, 1, 1, 1)) * eps
        # Use null class so adaLN conditioning is identical across images.
        labels = torch.full((bsz,), null_class, device=device, dtype=torch.long)

        # Feature capture only — dispatch directly through the JiT backbone,
        # skipping Denoiser.forward (which routes to _forward_cross_timestep).
        net(z, t, labels, capture_feat_layer=args.align_layer)
        feat = net._last_feat                     # (B, N, D)
        pooled = feat.mean(dim=1)                  # (B, D) — avg-pool over patch tokens
        feats_chunks.append(pooled.float().cpu())
        labels_chunks.append(y.long().cpu())

        if rank == 0 and step % 20 == 0:
            elapsed = time.time() - t0
            print(f"[probe]  {split_name} {step}/{len(loader)}  elapsed={elapsed:.0f}s")

    feats = torch.cat(feats_chunks, dim=0)
    labels = torch.cat(labels_chunks, dim=0)
    return feats, labels


# ----------------------------------------------------------------------------
# Linear classifier (rank-aware)
# ----------------------------------------------------------------------------

class FeatureDataset(torch.utils.data.Dataset):
    def __init__(self, feats, labels):
        self.feats = feats
        self.labels = labels

    def __len__(self):
        return self.feats.size(0)

    def __getitem__(self, i):
        return self.feats[i], self.labels[i]


def train_linear_classifier(train_feats, train_labels, val_feats, val_labels, args, device):
    """Train a single nn.Linear classifier on (concatenated) frozen features.

    Each rank holds a shard of train and val features. We use a DistributedSampler
    across the per-rank shards so all train images contribute one optimizer step
    per epoch in aggregate.
    """
    rank = misc.get_rank()
    world = misc.get_world_size()

    feat_dim = train_feats.size(1)
    classifier = nn.Linear(feat_dim, args.class_num).to(device)
    classifier = nn.parallel.DistributedDataParallel(classifier, device_ids=[args.gpu])

    # Per-rank dataset — each rank already has a unique shard from extract_features.
    # We don't need DistributedSampler here because shards are already disjoint.
    train_ds = FeatureDataset(train_feats, train_labels)
    val_ds = FeatureDataset(val_feats, val_labels)
    train_loader = torch.utils.data.DataLoader(
        train_ds, batch_size=args.probe_batch_size, shuffle=True,
        num_workers=2, pin_memory=True, drop_last=False,
    )
    val_loader = torch.utils.data.DataLoader(
        val_ds, batch_size=args.probe_batch_size, shuffle=False,
        num_workers=2, pin_memory=True, drop_last=False,
    )

    optimizer = torch.optim.AdamW(classifier.parameters(),
                                  lr=args.probe_lr, weight_decay=args.probe_weight_decay)
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(
        optimizer, T_max=args.probe_epochs * len(train_loader))

    history = []
    for epoch in range(args.probe_epochs):
        classifier.train()
        t0 = time.time()
        loss_sum, n_seen = 0.0, 0
        for feat, lbl in train_loader:
            feat = feat.to(device, non_blocking=True)
            lbl = lbl.to(device, non_blocking=True)
            logits = classifier(feat)
            loss = F.cross_entropy(logits, lbl)
            optimizer.zero_grad()
            loss.backward()
            optimizer.step()
            scheduler.step()
            loss_sum += loss.item() * lbl.size(0)
            n_seen += lbl.size(0)
        train_loss = misc.all_reduce_mean(loss_sum / max(n_seen, 1))

        # Eval
        classifier.eval()
        top1_local, top5_local, n_val = 0, 0, 0
        with torch.no_grad():
            for feat, lbl in val_loader:
                feat = feat.to(device, non_blocking=True)
                lbl = lbl.to(device, non_blocking=True)
                logits = classifier(feat)
                _, pred5 = logits.topk(5, dim=1)
                correct5 = pred5.eq(lbl.view(-1, 1)).any(dim=1)
                correct1 = pred5[:, 0].eq(lbl)
                top1_local += correct1.sum().item()
                top5_local += correct5.sum().item()
                n_val += lbl.size(0)

        # Aggregate val correctness across ranks (counts, then divide).
        if dist.is_initialized():
            t = torch.tensor([top1_local, top5_local, n_val], device=device, dtype=torch.float64)
            dist.all_reduce(t, op=dist.ReduceOp.SUM)
            top1_total, top5_total, n_total = t.tolist()
        else:
            top1_total, top5_total, n_total = top1_local, top5_local, n_val
        top1 = 100.0 * top1_total / max(n_total, 1)
        top5 = 100.0 * top5_total / max(n_total, 1)

        if rank == 0:
            print(f"[probe] epoch {epoch+1}/{args.probe_epochs}  "
                  f"train_loss={train_loss:.4f}  top1={top1:.2f}  top5={top5:.2f}  "
                  f"time={time.time()-t0:.1f}s")
        history.append({'epoch': epoch + 1, 'train_loss': float(train_loss),
                        'top1': float(top1), 'top5': float(top5)})

    return history


# ----------------------------------------------------------------------------
# Main
# ----------------------------------------------------------------------------

def main():
    args = get_args()
    misc.init_distributed_mode(args)
    device = torch.device('cuda')

    seed = args.seed + misc.get_rank()
    torch.manual_seed(seed)
    np.random.seed(seed)

    rank = misc.get_rank()

    # Build model with the same config as training (Denoiser owns net + SSL head).
    model = Denoiser(args).to(device)

    # Load checkpoint
    ckpt = torch.load(args.checkpoint, map_location='cpu', weights_only=False)
    model.load_state_dict(ckpt['model'])
    if args.use_ema:
        ema_state_dict = {n: ckpt['model_ema1'][n] for n, _ in model.named_parameters()}
        # Replace only param tensors; leave buffers untouched.
        for n, p in model.named_parameters():
            if n in ema_state_dict:
                p.data.copy_(ema_state_dict[n].to(device))
        if rank == 0:
            print(f"[probe] loaded EMA-1 weights from {args.checkpoint}")
    else:
        if rank == 0:
            print(f"[probe] loaded RAW (non-EMA) weights from {args.checkpoint}")
    del ckpt

    net = model.net  # frozen forward target — bypass Denoiser.forward
    for p in net.parameters():
        p.requires_grad_(False)
    net.eval()

    # Datasets — simple deterministic transforms (no random aug).
    transform = transforms.Compose([
        transforms.Lambda(lambda img: center_crop_arr(img, args.img_size)),
        transforms.PILToTensor(),
    ])
    train_set = datasets.ImageFolder(os.path.join(args.data_path, 'train'), transform=transform)
    val_set = datasets.ImageFolder(os.path.join(args.data_path, 'val'), transform=transform)

    train_sampler = torch.utils.data.DistributedSampler(
        train_set, num_replicas=misc.get_world_size(), rank=rank, shuffle=False)
    val_sampler = torch.utils.data.DistributedSampler(
        val_set, num_replicas=misc.get_world_size(), rank=rank, shuffle=False)
    train_loader = torch.utils.data.DataLoader(
        train_set, sampler=train_sampler, batch_size=args.feat_batch_size,
        num_workers=args.num_workers, pin_memory=True, drop_last=False)
    val_loader = torch.utils.data.DataLoader(
        val_set, sampler=val_sampler, batch_size=args.feat_batch_size,
        num_workers=args.num_workers, pin_memory=True, drop_last=False)

    if rank == 0:
        print(f"[probe] dataset: train={len(train_set)} val={len(val_set)} (per-rank shards)")
        print(f"[probe] eval_t={args.eval_t}  align_layer={args.align_layer}")

    # 1) Feature extraction (per-rank shards, kept on CPU)
    with torch.amp.autocast('cuda', dtype=torch.bfloat16):
        train_feats, train_labels = extract_features(net, train_loader, args, device, 'train')
        val_feats, val_labels = extract_features(net, val_loader, args, device, 'val')
    if rank == 0:
        print(f"[probe] features extracted; train shard: {tuple(train_feats.shape)} val shard: {tuple(val_feats.shape)}")

    # 2) Linear classifier
    history = train_linear_classifier(train_feats, train_labels, val_feats, val_labels, args, device)

    # 3) Persist
    if rank == 0:
        os.makedirs(os.path.dirname(args.output) or '.', exist_ok=True)
        result = {
            'checkpoint': args.checkpoint,
            'use_ema': bool(args.use_ema),
            'align_layer': args.align_layer,
            'eval_t': args.eval_t,
            'best_top1': max(h['top1'] for h in history),
            'best_top5': max(h['top5'] for h in history),
            'final_top1': history[-1]['top1'],
            'final_top5': history[-1]['top5'],
            'history': history,
        }
        with open(args.output, 'w') as f:
            json.dump(result, f, indent=2)
        print(f"[probe] wrote {args.output}")
        print(f"[probe] best top1 = {result['best_top1']:.2f}  final top1 = {result['final_top1']:.2f}")


if __name__ == '__main__':
    main()
