"""Spatial-structure visualization of the cross-timestep alignment target (2026-06-26).

Makes the paper's "spatial prior on the projector" claim concrete and visual:
the block-18 teacher features that our SiamFlow / xts-4to18-irepa head aligns to
carry PATCH-GRID SPATIAL STRUCTURE (object layout survives as a clean PCA feature
map), and that structure is what the iREPA conv projector (1x1 -> GELU -> 3x3 over
the GxG token grid) exploits. Scrambling the token order destroys the visible
layout — the same destruction the --cross_timestep_shuffle_tokens control applies
during training.

Eval-only, NO training. For --num_images real ImageNet-val images:
  1. noise each to the (clean) teacher timestep t_t: z = t_t*x0 + (1-t_t)*eps,
  2. forward z through the JiT backbone, capturing block-`--block` patch-token
     features via the SAME capture mechanism the training path uses
     (net(..., capture_feat_layer=block) -> net._last_feat, shape (B, N, D)),
  3. fit ONE global PCA over the (B*N, D) features so colors are comparable across
     images, take the top-3 components -> per-token RGB -> GxG feature map,
  4. draw a grid: [input | block-18 PCA feature map | tokens-shuffled feature map].

All linalg is done in float32 (a prior bf16 torch.linalg.eigh crashed), so features
are captured under autocast-off and .float()'d before PCA.

USAGE (single GPU; pass the SAME model args as the training run so Denoiser(args)
matches the saved state_dict):
  python eval_spatial_viz.py \
      --ckpt /path/to/JiT-L16-xts-4to18-irepa/checkpoint-last.pth \
      --data_path imagenet/ \
      --num_viz_images 8 --teacher_t 0.75 --block 18 \
      --output spatial_viz.png --seed 0
"""

import argparse
import os

import numpy as np
import torch
import torchvision.transforms as transforms
import torchvision.datasets as datasets

from main_jit import get_args_parser
from denoiser import Denoiser
from util.crop import center_crop_arr


def get_args():
    # Reuse the full training parser so Denoiser(args) builds the exact same
    # submodules as the checkpoint (cross-timestep head, etc.), then add the
    # visualization-specific flags on top.
    parser = get_args_parser()
    parser.add_argument('--ckpt', required=True,
                        help='Path to a trained JiT-L/16 checkpoint-*.pth.')
    parser.add_argument('--num_viz_images', type=int, default=8,
                        help='Number of ImageNet-val images to visualize (one row each). '
                             '(Distinct from --num_images, which is the generation count.)')
    parser.add_argument('--teacher_t', type=float, default=0.75,
                        help='Clean (teacher) timestep t_t to noise to; z = t_t*x0 + (1-t_t)*eps. '
                             'Default 0.75 is a typical teacher t_t in training: t_s = sigmoid(N(-0.8,0.8)) '
                             'has mean ~0.34, and t_t = t_s + U(0,1)*(1-t_s) has mean ~0.67 (right-skewed '
                             'toward clean), so 0.75 is a representative clean teacher view.')
    parser.add_argument('--block', type=int, default=18,
                        help='1-indexed transformer block whose patch-token output is captured '
                             '(matches the teacher align layer of xts-4to18).')
    parser.add_argument('--output', default='spatial_viz.png',
                        help='Output PNG path for the visualization grid.')
    parser.add_argument('--no_ema', dest='use_ema', action='store_false', default=True,
                        help='Visualize RAW (non-EMA) weights. Default uses EMA-1 (matches FID eval).')
    args = parser.parse_args()
    return args


def _load_checkpoint(model, ckpt_path, use_ema, device):
    """Load a Denoiser checkpoint, optionally swapping in EMA-1 weights — mirrors
    eval_ode_geometry.py / eval_linear_probe.py / engine_jit.evaluate."""
    ckpt = torch.load(ckpt_path, map_location='cpu', weights_only=False)
    model.load_state_dict(ckpt['model'])
    if use_ema and 'model_ema1' in ckpt:
        # Replace only param tensors with EMA-1; leave buffers untouched.
        ema1 = ckpt['model_ema1']
        for n, p in model.named_parameters():
            if n in ema1:
                p.data.copy_(ema1[n].to(device))
        print(f"loaded {ckpt_path} (EMA-1 weights)")
    else:
        print(f"loaded {ckpt_path} (RAW weights)")
    del ckpt


@torch.no_grad()
def _capture_block_features(net, z, t_scalar, block, class_num, device):
    """Forward z through the JiT backbone and return the captured block-`block`
    patch-token features (B, N, D) in float32. Uses the SAME mechanism as the
    training path: net(..., capture_feat_layer=block) -> net._last_feat (lead
    tokens already stripped). Null class so adaLN conditioning is identical
    across images (matches eval_linear_probe)."""
    bsz = z.size(0)
    labels = torch.full((bsz,), class_num, device=device, dtype=torch.long)  # null class
    net(z, t_scalar, labels, capture_feat_layer=block)
    feat = net._last_feat                       # (B, N, D)
    return feat.float()                          # fp32 for stable PCA/linalg


def _pca_rgb(feat, grid_size):
    """feat: (B, N, D) float32. Fit ONE global PCA on the (B*N, D) matrix (so the
    color basis is shared across all images -> colors are directly comparable
    across rows), project to the top-3 components, reshape per image to (G, G, 3),
    min-max normalize each image's map to [0,1] -> RGB feature maps.

    Returns rgb: (B, G, G, 3) float32 in [0,1]."""
    B, N, D = feat.shape
    G = grid_size
    assert N == G * G, f"expected N == G*G == {G*G}, got N={N}"
    x = feat.reshape(B * N, D)
    x = x - x.mean(dim=0, keepdim=True)
    # Top-3 right singular vectors = top-3 PCA directions (fp32 SVD; robust where a
    # bf16 eigendecomp previously crashed).
    U, S, Vh = torch.linalg.svd(x, full_matrices=False)
    comps = Vh[:3]                               # (3, D)
    proj = x @ comps.t()                         # (B*N, 3)
    proj = proj.reshape(B, G, G, 3)
    # Per-image min-max normalize to [0,1] so each map uses the full color range.
    flat = proj.reshape(B, -1, 3)
    mn = flat.min(dim=1, keepdim=True).values.reshape(B, 1, 1, 3)
    mx = flat.max(dim=1, keepdim=True).values.reshape(B, 1, 1, 3)
    rgb = (proj - mn) / (mx - mn).clamp_min(1e-8)
    return rgb


def main():
    args = get_args()

    if not args.data_path or not os.path.isdir(args.data_path):
        raise SystemExit(
            f"--data_path must point to an ImageNet-val ImageFolder dir; got "
            f"{args.data_path!r}. Run prepare_imagenet_val.py first and pass "
            f"--data_path <imagenet dir> (expects a 'val/' subdir).")

    # matplotlib is import-deferred so an arg/data error fails fast without it.
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt

    torch.manual_seed(args.seed)
    np.random.seed(args.seed)

    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    if device.type == 'cuda':
        torch.cuda.set_device(0)

    # Build the model exactly as main_jit / the other eval scripts do.
    model = Denoiser(args).to(device)
    _load_checkpoint(model, args.ckpt, args.use_ema, device)
    model.eval()
    net = model.net
    for p in net.parameters():
        p.requires_grad_(False)

    # Grid size for the captured patch-token features. L/16 @ 256x256 => G = 16
    # (256/16), N = 256 tokens. Derived from the backbone so it stays correct for
    # any model/img_size.
    G = int(round(net.x_embedder.num_patches ** 0.5))

    # ImageNet-val data, same deterministic transform as eval_linear_probe.
    val_dir = os.path.join(args.data_path, 'val')
    if not os.path.isdir(val_dir):
        # Allow --data_path to point straight at the val ImageFolder.
        val_dir = args.data_path
    transform = transforms.Compose([
        transforms.Lambda(lambda img: center_crop_arr(img, args.img_size)),
        transforms.PILToTensor(),
    ])
    val_set = datasets.ImageFolder(val_dir, transform=transform)

    # Deterministically pick num_images images (seeded permutation of the dataset).
    g = torch.Generator().manual_seed(args.seed)
    perm = torch.randperm(len(val_set), generator=g)[:args.num_viz_images].tolist()
    imgs = torch.stack([val_set[i][0] for i in perm], dim=0)       # (B, 3, H, W) uint8
    x0 = imgs.to(device).float().div_(255.0) * 2.0 - 1.0           # [-1, 1], matches training

    # Noise to the clean teacher timestep t_t: z = t_t*x0 + (1-t_t)*eps.
    t_t = float(args.teacher_t)
    eps = torch.randn(x0.shape, generator=torch.Generator(device='cpu').manual_seed(args.seed)).to(device)
    eps = eps * args.noise_scale
    z = t_t * x0 + (1.0 - t_t) * eps
    t_scalar = torch.full((z.size(0),), t_t, device=device, dtype=torch.float32)

    # Capture block features in float32 with autocast OFF (numerical stability for PCA).
    with torch.amp.autocast(device.type, enabled=False):
        feat = _capture_block_features(net, z, t_scalar, args.block, args.class_num, device)

    rgb = _pca_rgb(feat, G).cpu().numpy()                          # (B, G, G, 3) in [0,1]

    # Single FIXED random permutation of the N tokens, reused for every row so the
    # "tokens shuffled" panel is reproducible (mirrors the training-time control,
    # which uses a fixed per-module perm). Shuffle the PCA-RGB token map directly.
    N = G * G
    shuffle_perm = torch.randperm(N, generator=torch.Generator().manual_seed(args.seed)).numpy()
    rgb_flat = rgb.reshape(rgb.shape[0], N, 3)
    rgb_shuf = rgb_flat[:, shuffle_perm, :].reshape(rgb.shape[0], G, G, 3)

    # Input images back to [0,1] HWC for display.
    inp = ((x0.clamp(-1, 1) + 1.0) / 2.0).permute(0, 2, 3, 1).cpu().numpy()  # (B, H, W, 3)

    # Build the figure grid: one row per image, columns = [input | features | shuffled].
    B = rgb.shape[0]
    col_titles = ['input', f'block-{args.block} features', 'tokens shuffled']
    fig, axes = plt.subplots(B, 3, figsize=(3 * 2.4, B * 2.4))
    if B == 1:
        axes = axes.reshape(1, 3)
    for r in range(B):
        panels = [inp[r], rgb[r], rgb_shuf[r]]
        for c in range(3):
            ax = axes[r, c]
            # nearest upsample of the GxG feature maps to the input resolution.
            interp = 'nearest' if c > 0 else None
            ax.imshow(panels[c], interpolation=interp)
            ax.set_xticks([]); ax.set_yticks([])
            for spine in ax.spines.values():
                spine.set_visible(False)
            if r == 0:
                ax.set_title(col_titles[c], fontsize=11)
    plt.tight_layout()
    fig.savefig(args.output, dpi=150, bbox_inches='tight')
    plt.close(fig)

    print(f"saved spatial viz to {args.output}  (grid: {B} rows x 3 cols, "
          f"feature grid G={G} -> N={N} tokens, teacher_t={t_t}, block={args.block})")


if __name__ == '__main__':
    main()
