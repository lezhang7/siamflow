"""Geometry of the online and EMA alignment targets, measured where the loss acts (eval only).

Three measurements of why two nearly identical targets give different supervision:

E1  In the space the alignment loss acts on (projector + token standardization output), per token:
    delta = angle between the online and the EMA target, phi = angle between the student prediction
    q_s and the EMA target, the small-angle estimate delta / sin(phi), and the exact relative change
    of the gradient with respect to q_s when the target is switched. Done on a grid of (t_s, t_t)
    pairs and on pairs drawn as in training. On the training-style pairs, the same minibatch also
    gives the relative difference of the alignment gradient with respect to the parameters of blocks
    1-4 (through the Jacobians), so all three levels are measured on identical inputs.
    Run: SiamFlow + EMA teacher.
E2  Lag direction in backbone space (block-18 features): per token, the cosine between the lag
    a_k = f_EMA(k) - f_online(k) at checkpoint k and the online feature's motion to the next
    checkpoint, m = f_online(k+100) - f_online(k), and to the previous one. Negative values mean the
    EMA target sits where the network was. The EMA window (decay 0.9999) is about 8 epochs and the
    checkpoints are 100 epochs apart, so this tests whether the lag points backward along the
    long-range trajectory.
E3  Student--target cosine per (t_s, t_t) pair for the online run and the EMA run,
    each against its own target. Read against the logged training cosine as a check of the pipeline.

Training weights (ckpt['model']) are used throughout, because the training loss and the earlier
gradient probe act on them; the sampling EMA is not involved here. Independent noise per view,
real class labels on every row, ImageNet images of --image_split chosen by seed. t = 1 is CLEAN.
"""
import argparse
import json
import math
import os

import torch
import torch.nn.functional as F
import torchvision.datasets as datasets
import torchvision.transforms as transforms

from denoiser import Denoiser
from main_jit import get_args_parser
from util.crop import center_crop_arr

DEG = 180.0 / math.pi


def get_args():
    p = get_args_parser()
    p.add_argument('--ema_ckpts', required=True, help='comma list epoch:path for the EMA-teacher run')
    p.add_argument('--online_ckpts', required=True, help='comma list epoch:path for the online run')
    p.add_argument('--n_images', type=int, default=128)
    p.add_argument('--image_split', default='train', choices=['train', 'val'],
                   help='use val when the train split is not available locally')
    p.add_argument('--t_grid', default='0.1,0.3,0.5,0.7,0.9')
    p.add_argument('--n_sampled', type=int, default=4, help='batches of training-distribution pairs')
    p.add_argument('--out_json', required=True)
    return p.parse_args()


def parse_list(s):
    out = []
    for item in s.split(','):
        ep, path = item.split(':', 1)
        out.append((int(ep), path))
    return sorted(out)


def load_training_weights(model, path, need_teacher):
    sd = torch.load(path, map_location='cpu', weights_only=False)['model']
    missing, _ = model.load_state_dict(sd, strict=False)
    prefixes = ('net.', 'cross_ts_head.') + (('teacher_net.',) if need_teacher else ())
    bad = [k for k in missing if k.startswith(prefixes)]
    assert not bad, f'{os.path.basename(path)}: {len(bad)} required keys missing, e.g. {bad[:3]}'
    print(f'loaded {path} (training weights; {len(missing)} missing keys outside the used modules)')


def angle(a, b):
    """Per-token angle in radians between (..., D) tensors."""
    return torch.arccos(F.cosine_similarity(a, b, dim=-1).clamp(-1.0, 1.0))


def q_grad_direction(q, p):
    """Component of the unit target orthogonal to the unit prediction: the gradient of
    -cos(q, p) with respect to q, up to the common factor -1/||q||."""
    qh, ph = F.normalize(q, dim=-1), F.normalize(p, dim=-1)
    return ph - (ph * qh).sum(-1, keepdim=True) * qh


def feat_grad(backbone, z, t, y, layer):
    backbone(z, t, y, capture_feat_layer=layer)
    return backbone._last_feat.float()


@torch.no_grad()
def feat(backbone, z, t, y, layer):
    backbone(z, t, y, capture_feat_layer=layer)
    return backbone._last_feat.float()


def main():
    args = get_args()
    dev = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    t_grid = [float(t) for t in args.t_grid.split(',')]
    grid_pairs = [(a, b) for a in t_grid for b in t_grid if b > a]

    model = Denoiser(args).to(dev).eval()
    assert getattr(model, 'teacher_net', None) is not None, 'build with --cross_timestep_use_ema_teacher'
    head, L_s, L_t = model.cross_ts_head, model.cross_ts_align_layer, model.cross_ts_align_layer_teacher

    # No fallback to data_path: ImageFolder on imagenet/ would read val/ as a single class.
    root = os.path.join(args.data_path, args.image_split)
    assert os.path.isdir(root), f'{root} not found'
    tf = transforms.Compose([transforms.Lambda(lambda im: center_crop_arr(im, args.img_size)),
                             transforms.PILToTensor()])
    ds = datasets.ImageFolder(root, transform=tf)
    assert len(ds.classes) == 1000, f'{root}: {len(ds.classes)} classes'
    idx = torch.randperm(len(ds), generator=torch.Generator().manual_seed(args.seed))[:args.n_images]
    x = torch.stack([ds[i][0] for i in idx.tolist()]).to(dev).float().div_(255.0) * 2 - 1
    y = torch.tensor([ds[i][1] for i in idx.tolist()], device=dev)
    B = x.size(0)
    gen = torch.Generator(device='cpu').manual_seed(args.seed + 7)
    noise = lambda: torch.randn(x.shape, generator=gen).to(dev) * args.noise_scale

    # Fixed pair set shared by every checkpoint and both runs: the grid, then training-style draws.
    pairs = [('grid', a, b, noise(), noise()) for a, b in grid_pairs]
    for _ in range(args.n_sampled):
        ts = model.sample_t(B, device=dev)
        tt = torch.maximum((ts + torch.rand(B, device=dev) * (1 - ts)).clamp(max=model.cross_ts_t_t_max), ts)
        pairs.append(('train', ts, tt, noise(), noise()))

    def views(kind, a, b, es, et):
        ts = torch.full((B,), a, device=dev) if kind == 'grid' else a
        tt = torch.full((B,), b, device=dev) if kind == 'grid' else b
        return ts, tt, ts.view(-1, 1, 1, 1) * x + (1 - ts.view(-1, 1, 1, 1)) * es, \
            tt.view(-1, 1, 1, 1) * x + (1 - tt.view(-1, 1, 1, 1)) * et

    results = {'E1': [], 'E1grad': [], 'E2': [], 'E3': []}
    lag_t = [t for t in t_grid if t >= 0.3]
    lag_noise = {t: noise() for t in lag_t}
    backbone_feats = {}   # epoch -> {'online': {t: tensor}, 'ema': {t: tensor}}, block L_t, on CPU

    def run_pairs(run, epoch, target_backbone, do_e1):
        for kind, a, b, es, et in pairs:
            label = f'{a:g}->{b:g}' if kind == 'grid' else 'train-draw'
            e3, e1 = {'cos': []}, {k: [] for k in ('delta', 'phi', 'phi_on', 'est', 'rel_tok', 'rel_all')}
            for s0 in range(0, B, 64):
                sl = slice(s0, s0 + 64)
                ts, tt, zs, zt = [v[sl] for v in views(kind, a, b, es, et)]
                with torch.no_grad(), torch.amp.autocast(dev.type, enabled=False):
                    p_s = head.project(feat(model.net, zs, ts, y[sl], L_s))
                    q_s = head.predict(p_s, ts, tt)
                    p_own = head.project(feat(target_backbone, zt, tt, y[sl], L_t))
                    e3['cos'].append(F.cosine_similarity(q_s, p_own, dim=-1).mean().item())
                    if do_e1:
                        p_on = head.project(feat(model.net, zt, tt, y[sl], L_t))
                        d, ph = angle(p_on, p_own), angle(q_s, p_own)
                        g_e, g_o = q_grad_direction(q_s, p_own), q_grad_direction(q_s, p_on)
                        e1['delta'].append(d.mean().item() * DEG)
                        e1['phi'].append(ph.mean().item() * DEG)
                        e1['phi_on'].append(angle(q_s, p_on).mean().item() * DEG)
                        e1['est'].append((d / ph.sin().clamp_min(1e-6)).mean().item())
                        e1['rel_tok'].append(((g_o - g_e).norm(dim=-1) / g_e.norm(dim=-1).clamp_min(1e-8))
                                             .mean().item())
                        e1['rel_all'].append(((g_o - g_e).norm() / g_e.norm()).item())
            if do_e1 and kind == 'train':
                blocks = list(model.net.blocks)[:L_s]
                for s0 in range(0, B, 32):
                    sl = slice(s0, s0 + 32)
                    ts, tt, zs, zt = [v[sl] for v in views(kind, a, b, es, et)]
                    with torch.no_grad(), torch.amp.autocast(dev.type, enabled=False):
                        p_own = head.project(feat(target_backbone, zt, tt, y[sl], L_t))
                        p_on = head.project(feat(model.net, zt, tt, y[sl], L_t))
                    params = [q for blk in blocks for q in blk.parameters()]
                    for q in params:
                        q.requires_grad_(True)
                    with torch.enable_grad(), torch.amp.autocast(dev.type, enabled=False):
                        q_s = head.predict(head.project(feat_grad(model.net, zs, ts, y[sl], L_s)), ts, tt)
                        l_e = -F.cosine_similarity(q_s, p_own, dim=-1).mean()
                        l_o = -F.cosine_similarity(q_s, p_on, dim=-1).mean()
                        g_e = torch.autograd.grad(l_e, params, retain_graph=True)
                        g_o = torch.autograd.grad(l_o, params)
                    for q in params:
                        q.requires_grad_(False)
                    k0 = 0
                    for bi, blk in enumerate(blocks):
                        nb = sum(1 for _ in blk.parameters())
                        ge = torch.cat([g.reshape(-1) for g in g_e[k0:k0 + nb]])
                        go = torch.cat([g.reshape(-1) for g in g_o[k0:k0 + nb]])
                        k0 += nb
                        results['E1grad'].append({'epoch': epoch, 'block': bi + 1,
                                                  'rel': ((go - ge).norm() / ge.norm()).item()})
            mean = lambda v: sum(v) / len(v)
            results['E3'].append({'run': run, 'epoch': epoch, 'pair': label, 'cos': mean(e3['cos'])})
            if do_e1:
                results['E1'].append({'epoch': epoch, 'pair': label, **{k: mean(v) for k, v in e1.items()}})

    for epoch, path in parse_list(args.ema_ckpts):
        load_training_weights(model, path, need_teacher=True)
        model.eval()
        run_pairs('ema', epoch, model.teacher_net, do_e1=True)
        store = {'online': {}, 'ema': {}}
        for t in lag_t:
            tv = torch.full((B,), t, device=dev)
            zt = t * x + (1 - t) * lag_noise[t]
            with torch.amp.autocast(dev.type, enabled=False):
                store['online'][t] = torch.cat([feat(model.net, zt[i:i + 64], tv[i:i + 64], y[i:i + 64], L_t)
                                                for i in range(0, B, 64)]).half().cpu()
                store['ema'][t] = torch.cat([feat(model.teacher_net, zt[i:i + 64], tv[i:i + 64], y[i:i + 64],
                                                  L_t) for i in range(0, B, 64)]).half().cpu()
        backbone_feats[epoch] = store
        print(f'[geom] ema run epoch {epoch}: done')

    eps = sorted(backbone_feats)
    for i, k in enumerate(eps):
        for t in lag_t:
            f_on, f_ema = backbone_feats[k]['online'][t].float(), backbone_feats[k]['ema'][t].float()
            lag = f_ema - f_on
            row = {'epoch': k, 't': t, 'lag_norm_rel': (lag.norm(dim=-1) / f_on.norm(dim=-1)).mean().item()}
            if i + 1 < len(eps):
                nxt = backbone_feats[eps[i + 1]]['online'][t].float() - f_on
                row['cos_lag_next'] = F.cosine_similarity(lag, nxt, dim=-1).mean().item()
                row['next_epoch'] = eps[i + 1]
            if i > 0:
                prv = f_on - backbone_feats[eps[i - 1]]['online'][t].float()
                row['cos_lag_prev'] = F.cosine_similarity(lag, prv, dim=-1).mean().item()
                row['prev_epoch'] = eps[i - 1]
            results['E2'].append(row)

    for epoch, path in parse_list(args.online_ckpts):
        load_training_weights(model, path, need_teacher=False)
        model.eval()
        run_pairs('online', epoch, model.net, do_e1=False)
        print(f'[geom] online run epoch {epoch}: done')

    assert results['E1'] and results['E2'] and results['E3'], 'a measurement produced no rows'
    with open(args.out_json, 'w') as f:
        json.dump(results, f, indent=1)

    print('\n=== E1: target geometry in the loss space (EMA run) ===')
    print(f"{'epoch':>5} {'pair':>10} {'delta':>7} {'phi':>7} {'est':>6} {'rel_tok':>8} {'rel_all':>8}")
    for r in results['E1']:
        print(f"{r['epoch']:>5} {r['pair']:>10} {r['delta']:7.2f} {r['phi']:7.2f} {r['est']:6.3f} "
              f"{r['rel_tok']:8.3f} {r['rel_all']:8.3f}")
    print('\n=== E1grad: alignment-gradient difference w.r.t. block parameters, same minibatches ===')
    import statistics
    for ep in sorted({r['epoch'] for r in results['E1grad']}):
        per = {}
        for r in results['E1grad']:
            if r['epoch'] == ep:
                per.setdefault(r['block'], []).append(r['rel'])
        print(f'epoch {ep}: ' + '  '.join(f'block {b}: {statistics.median(v):.3f}' for b, v in sorted(per.items())))
    print('\n=== E2: lag direction, block-18 backbone features (EMA run) ===')
    for r in results['E2']:
        print(f"epoch {r['epoch']:>3} t={r['t']:.1f}: |lag|/|f| {r['lag_norm_rel']:.4f}  "
              f"cos(lag, next) {r.get('cos_lag_next', float('nan')):+.4f}  "
              f"cos(lag, prev) {r.get('cos_lag_prev', float('nan')):+.4f}")
    print('\n=== E3: student-target cosine, each run against its own target ===')
    for r in results['E3']:
        if r['pair'] == 'train-draw':
            print(f"{r['run']:>6} epoch {r['epoch']:>3} train-draw: {r['cos']:.4f}")


if __name__ == '__main__':
    main()
