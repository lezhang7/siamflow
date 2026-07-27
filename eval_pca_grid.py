"""PCA feature-map grid across (block x timestep), comparing models (2026-07-18).

Tests the hypothesis that SiamFlow's spatial-structure regularizer sharpens the
HIGH-NOISE (small t) prediction: at each transformer block and each noise level,
render the patch-token features as a PCA->RGB map on the GxG grid, side by side for
baseline vs full (vs core). If the hypothesis holds, at small t (high noise) the
full model's maps show coherent object layout where the baseline's are still noise
-- and a per-panel spatial-autocorrelation score (Moran's I) makes that quantitative.

Eval-only, no training, single GPU. Feature capture uses the SAME mechanism as the
training path (net(..., capture_feat_layers=...) -> net._last_feats[block], lead
tokens stripped). All linalg in float32.

Load is strict=False and reads only net.* (+ EMA-1), so ONE Denoiser(args) build --
constructed with the FULL-method flags in the driver -- loads baseline / core / full
alike (the baseline's missing cross_ts_head.* is inert; we only read net).

USAGE (driver passes the full-method model flags so Denoiser(args) matches `full`):
  python eval_pca_grid.py \
    --ckpt full.pth --baseline_ckpt base.pth [--core_ckpt core.pth] \
    --data_path imagenet/ --blocks 4,8,12,18 --t_grid 0.1,0.3,0.5,0.7,0.9 \
    --num_viz_images 3 --out_dir out/
"""

import argparse
import csv
import os

import numpy as np
import torch
import torchvision.transforms as transforms
import torchvision.datasets as datasets

from main_jit import get_args_parser
from denoiser import Denoiser
from util.crop import center_crop_arr


def get_args():
    parser = get_args_parser()
    parser.add_argument('--ckpt', required=True, help='full (SiamFlow) checkpoint-*.pth')
    parser.add_argument('--baseline_ckpt', required=True, help='baseline (no-alignment) checkpoint-*.pth')
    parser.add_argument('--core_ckpt', default='', help='optional core (MLP-projector) checkpoint-*.pth')
    parser.add_argument('--blocks', default='4,8,12,18', help='comma list of 1-indexed blocks to probe')
    parser.add_argument('--t_grid', default='0.1,0.3,0.5,0.7,0.9',
                        help='comma list of timesteps (JiT: small t = high noise, large t = clean)')
    parser.add_argument('--num_viz_images', type=int, default=3)
    # NOTE: get_args_parser() ALREADY defines --output_dir; re-adding it raises
    # argparse.ArgumentError (default conflict_handler='error'). Use a distinct name.
    parser.add_argument('--out_dir', default='pca_grid_out')
    parser.add_argument('--no_ema', dest='use_ema', action='store_false', default=True,
                        help='use RAW weights (default: EMA-1, matching FID eval).')
    return parser.parse_args()


def load_net(model, net, ckpt_path, use_ema, device):
    """strict=False load of a Denoiser checkpoint; swap EMA-1 into net.* params."""
    ckpt = torch.load(ckpt_path, map_location='cpu', weights_only=False)
    missing, unexpected = model.load_state_dict(ckpt['model'], strict=False)
    if use_ema and 'model_ema1' in ckpt:
        ema1 = ckpt['model_ema1']
        hit = 0
        for n, p in net.named_parameters():
            key = 'net.' + n
            if key in ema1:
                p.data.copy_(ema1[key].to(device)); hit += 1
            elif n in ema1:
                p.data.copy_(ema1[n].to(device)); hit += 1
        print(f"loaded {os.path.basename(ckpt_path)} (EMA-1: {hit} net params; "
              f"{len(missing)} missing / {len(unexpected)} unexpected under strict=False)")
    else:
        print(f"loaded {os.path.basename(ckpt_path)} (RAW)")
    del ckpt


@torch.no_grad()
def capture(net, z, t_scalar, blocks, class_num, device):
    """One forward, capture all requested blocks -> {block: (B,N,D) fp32}."""
    bsz = z.size(0)
    labels = torch.full((bsz,), class_num, device=device, dtype=torch.long)  # null class
    net(z, t_scalar, labels, capture_feat_layers=set(int(b) for b in blocks))
    return {b: net._last_feats[b].float() for b in blocks}


def pca_project(feat_list, k=3):
    """feat_list: list over t of (B,N,D). Fit ONE PCA on the concat (so colors are
    comparable across t for this model+block); return list over t of (B,G,G,k) raw
    projections (PC1 = channel 0). G inferred from N."""
    B, N, D = feat_list[0].shape
    G = int(round(N ** 0.5))
    X = torch.cat([f.reshape(-1, D) for f in feat_list], dim=0)   # (nt*B*N, D)
    mean = X.mean(dim=0, keepdim=True)
    Xc = X - mean
    _, _, Vh = torch.linalg.svd(Xc, full_matrices=False)
    comps = Vh[:k]                                                # (k, D)
    out = []
    for f in feat_list:
        p = (f.reshape(-1, D) - mean) @ comps.t()                # (B*N, k)
        out.append(p.reshape(B, G, G, k))
    return out, G


def to_rgb(proj):
    """proj: (B,G,G,3) raw -> per-image min-max to [0,1]."""
    B = proj.shape[0]
    flat = proj.reshape(B, -1, 3)
    mn = flat.min(dim=1, keepdim=True).values.reshape(B, 1, 1, 3)
    mx = flat.max(dim=1, keepdim=True).values.reshape(B, 1, 1, 3)
    return ((proj - mn) / (mx - mn).clamp_min(1e-8)).cpu().numpy()


def morans_I(m):
    """Rook-adjacency Moran's I of a GxG map (higher = more spatially clustered)."""
    m = m - m.mean()
    denom = float((m * m).sum())
    if denom <= 0:
        return 0.0
    num = float((m[:-1, :] * m[1:, :]).sum() + (m[:, :-1] * m[:, 1:]).sum()) * 2.0
    G = m.shape[0]
    W = 2.0 * ((G - 1) * G + G * (G - 1))
    n = m.size
    return (n / W) * (num / denom)


def main():
    args = get_args()
    if not args.data_path or not os.path.isdir(args.data_path):
        raise SystemExit(f"--data_path must be an ImageNet dir with a val/ subdir; got {args.data_path!r}")

    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt

    torch.manual_seed(args.seed); np.random.seed(args.seed)
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    if device.type == 'cuda':
        torch.cuda.set_device(0)

    blocks = [int(b) for b in args.blocks.split(',') if b != '']
    t_grid = [float(t) for t in args.t_grid.split(',') if t != '']
    os.makedirs(args.out_dir, exist_ok=True)

    model = Denoiser(args).to(device).eval()
    net = model.net
    for p in net.parameters():
        p.requires_grad_(False)
    G0 = int(round(net.x_embedder.num_patches ** 0.5))

    # models to compare (order left->right in the grid)
    models = [('baseline', args.baseline_ckpt)]
    if args.core_ckpt:
        models.append(('core', args.core_ckpt))
    models.append(('full', args.ckpt))

    # data: fixed val images
    val_dir = os.path.join(args.data_path, 'val')
    if not os.path.isdir(val_dir):
        val_dir = args.data_path
    transform = transforms.Compose([
        transforms.Lambda(lambda img: center_crop_arr(img, args.img_size)),
        transforms.PILToTensor(),
    ])
    val_set = datasets.ImageFolder(val_dir, transform=transform)
    g = torch.Generator().manual_seed(args.seed)
    perm = torch.randperm(len(val_set), generator=g)[:args.num_viz_images].tolist()
    imgs = torch.stack([val_set[i][0] for i in perm], dim=0)
    x0 = imgs.to(device).float().div_(255.0) * 2.0 - 1.0
    B = x0.size(0)
    eps = torch.randn(x0.shape, generator=torch.Generator(device='cpu').manual_seed(args.seed)).to(device)
    eps = eps * args.noise_scale

    # capture: feats[tag][block] = list over t of (B,N,D)
    feats = {tag: {b: [] for b in blocks} for tag, _ in models}
    for tag, path in models:
        load_net(model, net, path, args.use_ema, device)
        model.eval()
        for t in t_grid:
            z = t * x0 + (1.0 - t) * eps
            ts = torch.full((B,), t, device=device, dtype=torch.float32)
            with torch.amp.autocast(device.type, enabled=False):
                cap = capture(net, z, ts, blocks, args.class_num, device)
            for b in blocks:
                feats[tag][b].append(cap[b])

    # PCA per (tag, block) across t; RGB maps + Moran's I (on PC1, mean over images)
    rgb = {tag: {} for tag, _ in models}       # rgb[tag][b] = list over t of (B,G,G,3)
    moran = {tag: {b: [] for b in blocks} for tag, _ in models}
    for tag, _ in models:
        for b in blocks:
            proj, G = pca_project(feats[tag][b], k=3)
            rgb[tag][b] = [to_rgb(p) for p in proj]
            for ti in range(len(t_grid)):
                mvals = [morans_I(proj[ti][i, :, :, 0].cpu().numpy()) for i in range(B)]
                moran[tag][b].append(float(np.mean(mvals)))

    # ---- Moran's I summary (the quantitative test of the hypothesis) ----
    csv_path = os.path.join(args.out_dir, 'moran_summary.csv')
    with open(csv_path, 'w', newline='') as fcsv:
        w = csv.writer(fcsv)
        w.writerow(['tag', 'block', 't', 'morans_I'])
        for tag, _ in models:
            for b in blocks:
                for ti, t in enumerate(t_grid):
                    w.writerow([tag, b, t, f"{moran[tag][b][ti]:.4f}"])
    print(f"[pca-grid] wrote {csv_path}")

    # summary plot: Moran's I vs t, one panel per block, a line per model
    ncol = len(blocks)
    figs, axes = plt.subplots(1, ncol, figsize=(3.2 * ncol, 3.0), squeeze=False)
    colors = {'baseline': '#B7B7B7', 'core': '#4E9A52', 'full': '#2352E5'}
    for j, b in enumerate(blocks):
        ax = axes[0, j]
        for tag, _ in models:
            ax.plot(t_grid, moran[tag][b], marker='o', ms=4, lw=1.8,
                    color=colors.get(tag, '#333'), label=tag)
        ax.set_title(f'block {b}', fontsize=11)
        ax.set_xlabel('t  (small = high noise)', fontsize=9)
        if j == 0:
            ax.set_ylabel("spatial structure\n(Moran's I of PC1)", fontsize=9)
        ax.tick_params(labelsize=8)
        if j == ncol - 1:
            ax.legend(fontsize=8, frameon=False)
    plt.tight_layout()
    figs.savefig(os.path.join(args.out_dir, 'moran_vs_t.png'), dpi=150, bbox_inches='tight')
    plt.close(figs)
    print(f"[pca-grid] wrote {os.path.join(args.out_dir, 'moran_vs_t.png')}")

    # inputs strip
    inp = ((x0.clamp(-1, 1) + 1) / 2).permute(0, 2, 3, 1).cpu().numpy()
    fig, axs = plt.subplots(1, B, figsize=(2.2 * B, 2.4), squeeze=False)
    for i in range(B):
        axs[0, i].imshow(inp[i]); axs[0, i].set_xticks([]); axs[0, i].set_yticks([])
        axs[0, i].set_title(f'img {i}', fontsize=10)
    plt.tight_layout()
    fig.savefig(os.path.join(args.out_dir, 'pca_grid_inputs.png'), dpi=150, bbox_inches='tight')
    plt.close(fig)

    # per-image grid: rows = blocks, cols = models x t (grouped by model)
    tags = [tag for tag, _ in models]
    nt = len(t_grid); ncols = len(tags) * nt
    for i in range(B):
        fig, axg = plt.subplots(len(blocks), ncols, figsize=(1.55 * ncols, 1.7 * len(blocks)), squeeze=False)
        for r, b in enumerate(blocks):
            for gi, tag in enumerate(tags):
                for ti, t in enumerate(t_grid):
                    c = gi * nt + ti
                    ax = axg[r, c]
                    ax.imshow(rgb[tag][b][ti][i], interpolation='nearest')
                    ax.set_xticks([]); ax.set_yticks([])
                    for sp in ax.spines.values():
                        sp.set_visible(False)
                    ax.text(0.5, -0.06, f"I={moran[tag][b][ti]:.2f}", transform=ax.transAxes,
                            ha='center', va='top', fontsize=6.5, color='#444')
                    if r == 0:
                        ax.set_title(f"{tag}\nt={t:g}" if ti == 0 else f"t={t:g}", fontsize=7.5)
                    if c == 0:
                        ax.set_ylabel(f"block {b}", fontsize=9)
        fig.suptitle(f"PCA feature maps  ·  img {i}  ·  columns grouped by model (left {'->'.join(tags)}), t small=high noise",
                     fontsize=9, y=1.005)
        plt.tight_layout()
        outp = os.path.join(args.out_dir, f'pca_grid_img{i}.png')
        fig.savefig(outp, dpi=150, bbox_inches='tight')
        plt.close(fig)
        print(f"[pca-grid] wrote {outp}")

    # honest one-line readout
    hi = [t for t in t_grid if t <= 0.3]
    if hi:
        def avg_hi(tag, b):
            return np.mean([moran[tag][b][ti] for ti, t in enumerate(t_grid) if t <= 0.3])
        print("\n[pca-grid] high-noise (t<=0.3) mean Moran's I, per block:")
        for b in blocks:
            line = "  block %2d: " % b + "  ".join(f"{tag}={avg_hi(tag,b):.3f}" for tag, _ in models)
            print(line)


if __name__ == '__main__':
    main()
