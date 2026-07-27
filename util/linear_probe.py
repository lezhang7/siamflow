"""In-loop ImageNet linear probe for JiT × cross-timestep SSL.

Called from the training loop after each FID eval (or at user-defined freq via
--probe_freq). Reuses the running DDP setup; extracts mean-pooled patch-token
features at the SSL alignment layer from clean inputs, trains a fresh linear
classifier on rank-local feature shards, reports ImageNet top-1 / top-5.

Probe protocol (matches standard SSL evaluation):
  - Frozen backbone, EMA-1 weights (same snapshot used for FID eval)
  - Forward at t = eval_t (default 1.0, fully clean under JiT z = t·x + (1-t)·e)
  - Null class embedding so adaLN conditioning doesn't leak labels
  - Mean-pool over patch tokens at align_layer
  - Train an nn.Linear(feat_dim, num_classes) classifier
"""

import time

import torch
import torch.nn as nn
import torch.nn.functional as F
import torch.distributed as dist

import util.misc as misc


@torch.no_grad()
def _extract_features(net, loader, args, device, align_layer, eval_t, null_class, split_name):
    """Run frozen `net` over `loader` and return mean-pooled patch features
    at align_layer plus their labels, on this rank's local shard.
    """
    net.eval()
    feats_chunks = []
    labels_chunks = []
    rank = misc.get_rank()
    if rank == 0:
        print(f"[probe] extracting {split_name}: {len(loader)} batches")
    t0 = time.time()
    for step, (x, y) in enumerate(loader):
        x = x.to(device, non_blocking=True).to(torch.float32).div_(255)
        x = x * 2.0 - 1.0
        bsz = x.size(0)
        t = torch.full((bsz,), eval_t, device=device, dtype=torch.float32)
        if eval_t >= 1.0 - 1e-6:
            z = x
        else:
            eps = torch.randn_like(x) * args.noise_scale
            z = t.view(-1, 1, 1, 1) * x + (1 - t.view(-1, 1, 1, 1)) * eps
        labels = torch.full((bsz,), null_class, device=device, dtype=torch.long)
        net(z, t, labels, capture_feat_layer=align_layer)
        pooled = net._last_feat.mean(dim=1)        # (B, D)
        feats_chunks.append(pooled.float().cpu())
        labels_chunks.append(y.long().cpu())
        if rank == 0 and step % 50 == 0:
            print(f"[probe]  {split_name} {step}/{len(loader)}  elapsed={time.time()-t0:.0f}s")
    feats = torch.cat(feats_chunks, dim=0)
    labels = torch.cat(labels_chunks, dim=0)
    if rank == 0:
        print(f"[probe] {split_name} done — local shard {tuple(feats.shape)}, total {time.time()-t0:.0f}s")
    return feats, labels


class _FeatureDataset(torch.utils.data.Dataset):
    def __init__(self, feats, labels):
        self.feats = feats
        self.labels = labels

    def __len__(self):
        return self.feats.size(0)

    def __getitem__(self, i):
        return self.feats[i], self.labels[i]


def _train_linear_classifier(train_feats, train_labels, val_feats, val_labels, args, device):
    """Train DDP linear classifier on rank-local feature shards, eval on val,
    return (best_top1, best_top5, history).
    """
    rank = misc.get_rank()
    feat_dim = train_feats.size(1)
    classifier = nn.Linear(feat_dim, args.class_num).to(device)
    classifier = nn.parallel.DistributedDataParallel(classifier, device_ids=[args.gpu])

    train_loader = torch.utils.data.DataLoader(
        _FeatureDataset(train_feats, train_labels),
        batch_size=args.probe_classifier_batch_size, shuffle=True,
        num_workers=2, pin_memory=True, drop_last=False,
    )
    val_loader = torch.utils.data.DataLoader(
        _FeatureDataset(val_feats, val_labels),
        batch_size=args.probe_classifier_batch_size, shuffle=False,
        num_workers=2, pin_memory=True, drop_last=False,
    )

    optimizer = torch.optim.AdamW(classifier.parameters(),
                                  lr=args.probe_classifier_lr,
                                  weight_decay=args.probe_classifier_wd)
    n_steps = max(1, args.probe_classifier_epochs * len(train_loader))
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=n_steps)

    history = []
    best_top1 = -1.0
    best_top5 = -1.0
    for epoch in range(args.probe_classifier_epochs):
        classifier.train()
        t0 = time.time()
        for feat, lbl in train_loader:
            feat = feat.to(device, non_blocking=True)
            lbl = lbl.to(device, non_blocking=True)
            logits = classifier(feat)
            loss = F.cross_entropy(logits, lbl)
            optimizer.zero_grad()
            loss.backward()
            optimizer.step()
            scheduler.step()

        classifier.eval()
        top1_local = top5_local = n_val = 0
        with torch.no_grad():
            for feat, lbl in val_loader:
                feat = feat.to(device, non_blocking=True)
                lbl = lbl.to(device, non_blocking=True)
                logits = classifier(feat)
                _, pred5 = logits.topk(5, dim=1)
                top1_local += pred5[:, 0].eq(lbl).sum().item()
                top5_local += pred5.eq(lbl.view(-1, 1)).any(dim=1).sum().item()
                n_val += lbl.size(0)
        if dist.is_initialized():
            t = torch.tensor([top1_local, top5_local, n_val], device=device, dtype=torch.float64)
            dist.all_reduce(t, op=dist.ReduceOp.SUM)
            top1_total, top5_total, n_total = t.tolist()
        else:
            top1_total, top5_total, n_total = top1_local, top5_local, n_val
        top1 = 100.0 * top1_total / max(n_total, 1)
        top5 = 100.0 * top5_total / max(n_total, 1)
        history.append({'epoch': epoch + 1, 'top1': top1, 'top5': top5})
        best_top1 = max(best_top1, top1)
        best_top5 = max(best_top5, top5)
        if rank == 0:
            print(f"[probe] cls epoch {epoch+1}/{args.probe_classifier_epochs}  "
                  f"top1={top1:.2f}  top5={top5:.2f}  ({time.time()-t0:.1f}s)")
    return best_top1, best_top5, history


def run_linear_probe(model_without_ddp, probe_train_loader, probe_val_loader, args,
                     epoch, device, log_writer=None, wandb_run=None, exp_log=None):
    """Inline ImageNet linear probe. Called from the training loop.

    1. Snapshot current model weights, swap in EMA-1.
    2. Extract features at align_layer for train + val.
    3. Train DDP linear classifier.
    4. Restore non-EMA weights.
    5. Log top-1 / top-5 to TB / wandb / jsonl alongside FID.
    """
    import copy
    rank = misc.get_rank()
    align_layer = args.probe_align_layer if args.probe_align_layer > 0 else args.cross_timestep_align_layer
    eval_t = args.probe_eval_t
    null_class = args.class_num

    if rank == 0:
        print(f"[probe] epoch={epoch}  align_layer={align_layer}  eval_t={eval_t}")

    # Snapshot + EMA swap (mirrors evaluate()).
    model_state_dict = copy.deepcopy(model_without_ddp.state_dict())
    ema_state_dict = copy.deepcopy(model_without_ddp.state_dict())
    for i, (name, _v) in enumerate(model_without_ddp.named_parameters()):
        ema_state_dict[name] = model_without_ddp.ema_params1[i]
    model_without_ddp.load_state_dict(ema_state_dict)
    if rank == 0:
        print("[probe] switched to EMA-1")

    try:
        net = model_without_ddp.net
        with torch.amp.autocast('cuda', dtype=torch.bfloat16):
            train_feats, train_labels = _extract_features(
                net, probe_train_loader, args, device,
                align_layer, eval_t, null_class, 'train')
            val_feats, val_labels = _extract_features(
                net, probe_val_loader, args, device,
                align_layer, eval_t, null_class, 'val')
        best_top1, best_top5, history = _train_linear_classifier(
            train_feats, train_labels, val_feats, val_labels, args, device)
    finally:
        # Always restore non-EMA weights so training resumes cleanly.
        model_without_ddp.load_state_dict(model_state_dict)
        if rank == 0:
            print("[probe] restored non-EMA weights")

    if rank == 0:
        print(f"[probe] epoch={epoch}  best_top1={best_top1:.2f}  best_top5={best_top5:.2f}")
        if log_writer is not None:
            log_writer.add_scalar(f'probe/top1_layer{align_layer}', best_top1, epoch)
            log_writer.add_scalar(f'probe/top5_layer{align_layer}', best_top5, epoch)
        if wandb_run is not None:
            wandb_run.log({
                f'probe/top1_layer{align_layer}': best_top1,
                f'probe/top5_layer{align_layer}': best_top5,
                'probe/epoch': epoch,
            })
        if exp_log is not None:
            exp_log.log({
                'event': 'linear_probe',
                'epoch': epoch,
                'align_layer': int(align_layer),
                'eval_t': float(eval_t),
                'best_top1': float(best_top1),
                'best_top5': float(best_top5),
                'history': history,
            })
    return best_top1, best_top5
