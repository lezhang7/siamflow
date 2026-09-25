"""PCA feature maps of one image set across models, training checkpoints and noise levels.

The question this answers visually is what the self-alignment does to the backbone: the student
feature of a noisy view is trained to predict the teacher feature of a cleaner view, so an aligned
model's early features should keep the image's layout when the input is noisy, while an unaligned
model's features at the same block should follow the noise. Cross-noise retrieval measures the same
property with a number; this script draws it.

For every (model, checkpoint) it captures patch-token features at the requested blocks for a fixed
image set at each noise level t, then fits ONE PCA per (model, checkpoint, block), pooled over all
noise levels and images, so that colours are comparable along a row (the same image at different
t). Colours are NOT comparable across models or checkpoints: those have different feature spaces
and PCA signs, so a figure must be read for layout, not colour correspondence.

A second variant subtracts, at every token position, the mean feature over a larger image set
(--num_stat_images) before the PCA. Positional information is shared by all images, and in a
transformer with fixed position embeddings it can dominate the leading components, so that every
map shows the position grid instead of the image. Both variants are saved; a figure must say which
one it shows.

Also written, for the caption: the mean per-token cosine similarity between a feature at noise
level t and the same image's feature at the cleanest t in the grid, before and after subtracting
the per-level mean feature. Each noise level uses its own noise draw, as in the retrieval protocol,
and the draws are identical for every model.

Reuses load_net / capture / pca_project from eval_pca_grid.py, whose loading path has been run
before: one Denoiser built with the SiamFlow flags loads the unaligned, online and EMA-teacher
checkpoints alike (strict=False, only net.* is read, the sampling EMA-1 weights are swapped in).
t = 1 is CLEAN and t = 0 is pure noise in this codebase.

Output: pca_ckpt.npz (inputs, noisy inputs, raw PCA projections), consistency.json, and quick-look
PNGs.
"""
import json
import os

import numpy as np
import torch
import torchvision.datasets as datasets
import torchvision.transforms as transforms

from denoiser import Denoiser
from eval_pca_grid import capture, load_net, pca_project
from main_jit import get_args_parser
from util.crop import center_crop_arr


def get_args():
    p = get_args_parser()
    p.add_argument('--spec', required=True,
                   help='comma list of tag:stage:path, e.g. online:100:/ck/online_100.pth')
    p.add_argument('--blocks', default='4,12,18')
    p.add_argument('--t_grid', default='0.1,0.3,0.5,0.7,0.9')
    p.add_argument('--num_viz_images', type=int, default=8)
    p.add_argument('--num_stat_images', type=int, default=64,
                   help='images used for the per-position mean and the consistency numbers; the first '
                        '--num_viz_images of them are the ones drawn')
    p.add_argument('--out_dir', default='pca_ckpt_out')
    p.add_argument('--no_ema', dest='use_ema', action='store_false', default=True)
    return p.parse_args()


def mean_cos(a, b):
    """Mean over images and tokens of the cosine between matching tokens of a and b, (B,N,D)."""
    return float(torch.nn.functional.cosine_similarity(a, b, dim=-1).mean())


def main():
    args = get_args()
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    blocks = [int(b) for b in args.blocks.split(',') if b]
    t_grid = [float(t) for t in args.t_grid.split(',') if t]
    spec = []
    for item in args.spec.split(','):
        tag, stage, path = item.split(':', 2)
        spec.append((tag, stage, path))
    os.makedirs(args.out_dir, exist_ok=True)

    model = Denoiser(args).to(device).eval()
    net = model.net
    for prm in net.parameters():
        prm.requires_grad_(False)

    # A fixed image set, chosen by seed and not by inspection.
    val_dir = os.path.join(args.data_path, 'val')
    tf = transforms.Compose([transforms.Lambda(lambda im: center_crop_arr(im, args.img_size)),
                             transforms.PILToTensor()])
    val = datasets.ImageFolder(val_dir if os.path.isdir(val_dir) else args.data_path, transform=tf)
    perm = torch.randperm(len(val), generator=torch.Generator().manual_seed(args.seed))
    n_stat = max(args.num_stat_images, args.num_viz_images)
    idx = perm[:n_stat].tolist()
    x0 = torch.stack([val[i][0] for i in idx]).to(device).float().div_(255.0) * 2.0 - 1.0
    labels = [int(val[i][1]) for i in idx]
    B = x0.size(0)
    V = args.num_viz_images

    # One independent noise draw per noise level, identical for every model.
    eps = [torch.randn(x0.shape, generator=torch.Generator().manual_seed(args.seed + 1000 * (k + 1)))
           .to(device) * args.noise_scale for k in range(len(t_grid))]
    z = [t * x0 + (1.0 - t) * e for t, e in zip(t_grid, eps)]

    to_u8 = lambda x: ((x.clamp(-1, 1) + 1) * 127.5).round().byte().permute(0, 2, 3, 1).cpu().numpy()
    arrays = {'inputs': to_u8(x0[:V]), 'labels': np.array(labels[:V]), 'image_index': np.array(idx[:V]),
              't_grid': np.array(t_grid), 'blocks': np.array(blocks)}
    for k, t in enumerate(t_grid):
        arrays[f'noisy_t{t:g}'] = to_u8(z[k][:V])
    consistency = []
    ref = t_grid.index(max(t_grid))

    for tag, stage, path in spec:
        load_net(model, net, path, args.use_ema, device)
        model.eval()
        feats = {b: [] for b in blocks}
        for k, t in enumerate(t_grid):
            ts = torch.full((B,), t, device=device, dtype=torch.float32)
            parts = {b: [] for b in blocks}
            for s0 in range(0, B, 32):
                with torch.amp.autocast(device.type, enabled=False):
                    cap = capture(net, z[k][s0:s0 + 32], ts[s0:s0 + 32], blocks, args.class_num, device)
                for b in blocks:
                    parts[b].append(cap[b])
            for b in blocks:
                feats[b].append(torch.cat(parts[b], dim=0))
        for b in blocks:
            viz = [f[:V] for f in feats[b]]
            proj, _ = pca_project(viz, k=3)
            nopos = [f[:V] - f.mean(dim=0, keepdim=True) for f in feats[b]]
            proj_np, _ = pca_project(nopos, k=3)
            for k, t in enumerate(t_grid):
                arrays[f'proj|{tag}|{stage}|{b}|{t:g}'] = proj[k].cpu().numpy().astype(np.float32)
                arrays[f'projnopos|{tag}|{stage}|{b}|{t:g}'] = proj_np[k].cpu().numpy().astype(np.float32)
            centred = [f - f.mean(dim=(0, 1), keepdim=True) for f in feats[b]]
            for k, t in enumerate(t_grid):
                consistency.append({
                    'tag': tag, 'stage': stage, 'block': b, 't': t, 't_ref': t_grid[ref],
                    'cos_to_ref': mean_cos(feats[b][k], feats[b][ref]),
                    'cos_to_ref_centred': mean_cos(centred[k], centred[ref]),
                })
        print(f'[pca-ckpt] {tag} {stage}: done')

    np.savez_compressed(os.path.join(args.out_dir, 'pca_ckpt.npz'), **arrays)
    with open(os.path.join(args.out_dir, 'consistency.json'), 'w') as f:
        json.dump({'spec': [s[:2] for s in spec], 'rows': consistency}, f, indent=1)

    # Quick-look grids for the task log: one PNG per (image, block); rows = model x stage, cols = t.
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    rows = [(tag, stage) for tag, stage, _ in spec]
    for variant in ('proj', 'projnopos'):
     for b in blocks:
        for i in range(V):
            fig, ax = plt.subplots(len(rows) + 1, len(t_grid), figsize=(1.4 * len(t_grid),
                                                                         1.4 * (len(rows) + 1)))
            for k, t in enumerate(t_grid):
                ax[0, k].imshow(arrays[f'noisy_t{t:g}'][i]); ax[0, k].set_title(f't={t:g}', fontsize=7)
            for r, (tag, stage) in enumerate(rows, start=1):
                row = np.stack([arrays[f'{variant}|{tag}|{stage}|{b}|{t:g}'][i] for t in t_grid])
                lo = row.reshape(-1, 3).min(0); hi = row.reshape(-1, 3).max(0)
                for k in range(len(t_grid)):
                    ax[r, k].imshow((row[k] - lo) / np.maximum(hi - lo, 1e-8), interpolation='nearest')
                ax[r, 0].set_ylabel(f'{tag}\n{stage}', fontsize=7)
            for a in ax.ravel():
                a.set_xticks([]); a.set_yticks([])
            fig.tight_layout()
            fig.savefig(os.path.join(args.out_dir, f'quick_{variant}_b{b}_img{i}.png'), dpi=110)
            plt.close(fig)

    print('\n[pca-ckpt] mean cosine to the cleanest level (raw / mean-subtracted):')
    for r in consistency:
        if r['t'] != r['t_ref']:
            print(f"  {r['tag']:9} {r['stage']:>4} block {r['block']:2d} t={r['t']:.1f}: "
                  f"{r['cos_to_ref']:.4f} / {r['cos_to_ref_centred']:.4f}")


if __name__ == '__main__':
    main()
