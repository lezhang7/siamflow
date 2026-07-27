"""Frequency-domain mechanism test for SiamFlow (2026-07-05).

Tests the frequency-band hypothesis of the SiamFlow theory section ("Frequency
framework"): the cross-timestep SSL alignment should lower the model's per-frequency
DENOISING error of xhat0 = F_theta(z_t, t, y) specifically in a MID spatial-frequency
band -- the band where the clean teacher can resolve structure the noisy student
cannot -- and the reduction should be LARGER at high noise (small t). This is the
cheap, decisive, EVAL-ONLY test (no training, no sampling): it measures the learned
posterior mean xhat0 directly, so if the SSL gain lives at the xhat0 level (as the
theory claims) it must show up here.

Two modes:
  (A) per-model  : load ONE checkpoint; for a grid of timesteps t, noise real
                   ImageNet images (z_t = t*x0 + (1-t)*eps, large t = cleaner),
                   predict xhat0, and compute the radially-averaged power spectrum
                   (RAPSD) of the error (xhat0 - x0). Saves a (num_t x num_freq)
                   error-power matrix + the signal RAPSD to --out_npz.
  (B) compare    : load >=2 per-model npz files and plot, as (t x freq) heatmaps,
                   the RELATIVE error reduction of each model vs the first
                   (baseline), + line cuts + band-integrated gain-vs-t. Shows WHERE
                   in (t, frequency) one model beats another.

xhat0 uses ONLY the backbone forward (the SSL projector/predictor is inference-inert),
so we load with strict=False and read only net.* -- the SAME minimal args work for
SiamFlow / baseline / core / SRA checkpoints (no per-ckpt head flags needed). We
measure the raw CONDITIONAL prediction (no CFG): CFG is a sampling-time trick,
orthogonal to the estimator quality the theory is about.

USAGE
  # per model (repeat for each checkpoint; same args every time)
  python eval_freq_analysis.py --model JiT-L/16 --img_size 256 \
      --ckpt /path/JiT-L16-xts-4to18-irepa/checkpoint-last.pth \
      --data_path imagenet/ --num_images 128 --out_npz freq_siamflow.npz
  python eval_freq_analysis.py --model JiT-L/16 --img_size 256 \
      --ckpt /path/JiT-L16-baseline/checkpoint-last.pth \
      --data_path imagenet/ --num_images 128 --out_npz freq_baseline.npz

  # compare + plot (first npz is the baseline reference)
  python eval_freq_analysis.py --compare freq_baseline.npz freq_siamflow.npz \
      --labels baseline SiamFlow --output freq_analysis.png
"""

import argparse
import os

import numpy as np

try:                        # torch is only needed for mode A (per-model forward);
    import torch            # mode B (compare/plot) runs on numpy+matplotlib alone,
except ImportError:         # so a plotting-only box without torch still works.
    torch = None


# ----------------------------------------------------------------------------- #
# Radial power-spectrum helpers (shared by both modes).
# ----------------------------------------------------------------------------- #
def _radial_index(H, W, device):
    """Radial-frequency bin index (fftshifted) for an H x W spectrum.
    Returns (rid: (H,W) long bin index, freq: (nbins,) cycles/pixel of each bin)."""
    ky = torch.fft.fftshift(torch.fft.fftfreq(H, d=1.0)).to(device)   # cyc/px in [-0.5, 0.5)
    kx = torch.fft.fftshift(torch.fft.fftfreq(W, d=1.0)).to(device)
    KY, KX = torch.meshgrid(ky, kx, indexing='ij')
    kr = torch.sqrt(KY ** 2 + KX ** 2)                                # radial freq (cyc/px)
    rid = torch.round(kr * H).long()                                  # one bin per integer radius
    nbins = int(rid.max().item()) + 1
    freq = torch.arange(nbins, device=device).float() / float(H)      # bin center in cyc/px
    return rid, freq, nbins


def _power_sum(img):
    """img: (B,C,H,W) real -> (H,W) sum-over-batch, mean-over-channel power (fftshifted)."""
    F = torch.fft.fft2(img)
    P = (F.real ** 2 + F.imag ** 2)                                   # (B,C,H,W)
    P = torch.fft.fftshift(P, dim=(-2, -1))
    return P.mean(dim=1).sum(dim=0)                                   # (H,W)


def _rapsd(power2d, rid, nbins):
    """power2d: (H,W) -> (nbins,) radial mean."""
    flat_p = power2d.reshape(-1)
    flat_r = rid.reshape(-1)
    sums = torch.zeros(nbins, device=power2d.device).scatter_add_(0, flat_r, flat_p)
    cnts = torch.zeros(nbins, device=power2d.device).scatter_add_(0, flat_r, torch.ones_like(flat_p))
    return (sums / cnts.clamp_min(1.0))


# ----------------------------------------------------------------------------- #
# Mode A: per-model per-(t, frequency) denoising-error spectrum.
# ----------------------------------------------------------------------------- #
def run_per_model(args):
    assert torch is not None, "mode A (--ckpt) needs PyTorch installed."
    import torchvision.transforms as transforms
    import torchvision.datasets as datasets
    from main_jit import get_args_parser  # noqa: F401  (parser already built in get_args)
    from denoiser import Denoiser
    from util.crop import center_crop_arr

    if not args.data_path or not os.path.isdir(args.data_path):
        raise SystemExit(f"--data_path must point to an ImageNet dir with a val/ subdir; got {args.data_path!r}")

    torch.manual_seed(args.seed)
    np.random.seed(args.seed)
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    if device.type == 'cuda':
        torch.cuda.set_device(0)

    # Build backbone exactly like the other eval scripts; load net.* with strict=False
    # (the SSL head is inference-inert and may be absent from this minimal build).
    model = Denoiser(args).to(device)
    ckpt = torch.load(args.ckpt, map_location='cpu', weights_only=False)
    missing, unexpected = model.load_state_dict(ckpt['model'], strict=False)
    net_missing = [k for k in missing if k.startswith('net.')]
    assert not net_missing, f"backbone keys missing from checkpoint: {net_missing[:6]}"
    if args.use_ema and 'model_ema1' in ckpt:
        ema1 = ckpt['model_ema1']
        for n, p in model.named_parameters():
            if n in ema1:
                p.data.copy_(ema1[n].to(device))
        print(f"loaded {args.ckpt} (EMA-1 weights; ignored {len(unexpected)} non-backbone keys)")
    else:
        print(f"loaded {args.ckpt} (RAW weights; ignored {len(unexpected)} non-backbone keys)")
    del ckpt
    model.eval()
    net = model.net
    for p in net.parameters():
        p.requires_grad_(False)

    # ImageNet images, deterministic center-crop transform (matches eval_spatial_viz).
    val_dir = os.path.join(args.data_path, 'val')
    if not os.path.isdir(val_dir):
        val_dir = args.data_path
    transform = transforms.Compose([
        transforms.Lambda(lambda img: center_crop_arr(img, args.img_size)),
        transforms.PILToTensor(),
    ])
    val_set = datasets.ImageFolder(val_dir, transform=transform)
    g = torch.Generator().manual_seed(args.seed)
    perm = torch.randperm(len(val_set), generator=g)[:args.num_images].tolist()
    items = [val_set[i] for i in perm]
    imgs = torch.stack([it[0] for it in items], dim=0)                 # (N,3,H,W) uint8
    tgt = torch.tensor([it[1] for it in items], dtype=torch.long)      # (N,) class labels
    x0_all = imgs.float().div_(255.0) * 2.0 - 1.0                      # [-1,1], matches training
    N = x0_all.size(0)
    H = W = args.img_size

    rid, freq, nbins = _radial_index(H, W, device)
    t_grid = [float(s) for s in args.t_grid.split(',') if s.strip()]
    err_rapsd = np.zeros((len(t_grid), nbins), dtype=np.float64)

    # Signal RAPSD (once): the power spectrum of the clean images = S(f).
    with torch.no_grad(), torch.amp.autocast(device.type, enabled=False):
        accS = torch.zeros(H, W, device=device); nS = 0
        for s in range(0, N, args.batch_size):
            xb = x0_all[s:s + args.batch_size].to(device)
            accS += _power_sum(xb); nS += xb.size(0)
        signal_rapsd = _rapsd(accS / nS, rid, nbins).cpu().numpy()

    # Per-t error RAPSD of xhat0 - x0, averaged over images and --num_noise draws.
    gen = torch.Generator(device='cpu').manual_seed(args.seed + 1)
    for ti, t in enumerate(t_grid):
        with torch.no_grad(), torch.amp.autocast(device.type, enabled=False):
            accE = torch.zeros(H, W, device=device); nE = 0
            for _ in range(args.num_noise):
                for s in range(0, N, args.batch_size):
                    x0 = x0_all[s:s + args.batch_size].to(device)
                    b = x0.size(0)
                    eps = torch.randn(x0.shape, generator=gen).to(device) * args.noise_scale
                    z = t * x0 + (1.0 - t) * eps
                    t_scalar = torch.full((b,), t, device=device, dtype=torch.float32)
                    if args.use_null_class:
                        labels = torch.full((b,), args.class_num, device=device, dtype=torch.long)
                    else:
                        labels = tgt[s:s + b].to(device)
                    xhat0 = net(z, t_scalar, labels)[0]                # (b,3,H,W) predicted clean image
                    accE += _power_sum(xhat0 - x0); nE += b
            err_rapsd[ti] = _rapsd(accE / nE, rid, nbins).cpu().numpy()
        print(f"  t={t:.3f}  mean-err-power={err_rapsd[ti].mean():.4e}")

    np.savez(args.out_npz,
             t_grid=np.array(t_grid), k=freq.cpu().numpy(),
             err_rapsd=err_rapsd, signal_rapsd=signal_rapsd,
             label=args.label or os.path.basename(os.path.dirname(args.ckpt)),
             num_images=N, num_noise=args.num_noise,
             use_null_class=bool(args.use_null_class))
    print(f"saved {args.out_npz}  (t={len(t_grid)} x freq={nbins}, N={N} imgs x {args.num_noise} noise)")


# ----------------------------------------------------------------------------- #
# Mode B: compare per-model spectra and plot where the gain lives.
# ----------------------------------------------------------------------------- #
def run_compare(args):
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt

    D = [np.load(f, allow_pickle=True) for f in args.compare]
    t = D[0]['t_grid']; k = D[0]['k']
    labels = args.labels if args.labels else [str(d['label']) for d in D]
    for d in D[1:]:
        assert np.allclose(d['t_grid'], t) and np.allclose(d['k'], k), \
            "npz files must share the same t_grid and k axis (rerun mode A with matching flags)"
    E = [d['err_rapsd'] for d in D]                                    # each (T, K)
    base = E[0]                                                        # first = reference
    kmax = args.freq_max
    kmask = k <= kmax
    kk = k[kmask]

    n_other = len(D) - 1
    fig, axes = plt.subplots(2, max(n_other, 2), figsize=(5.2 * max(n_other, 2), 8.4))
    if axes.ndim == 1:
        axes = axes.reshape(2, -1)

    band = {'low (<0.10)': (k < 0.10), 'mid (0.10-0.30)': (k >= 0.10) & (k < 0.30),
            'high (>=0.30)': (k >= 0.30)}
    print(f"\n=== relative error reduction vs '{labels[0]}' (positive = better), mean over freq band ===")
    for j in range(1, len(D)):
        rel = (base - E[j]) / np.clip(base, 1e-12, None)              # (T,K) positive = model j better
        # (top) heatmap of relative reduction over (t, freq)
        ax = axes[0, j - 1]
        im = ax.imshow(rel[:, kmask], aspect='auto', origin='lower',
                       extent=[kk[0], kk[-1], t[0], t[-1]],
                       cmap='RdBu_r', vmin=-args.vlim, vmax=args.vlim)
        ax.set_title(f"{labels[j]} vs {labels[0]}\nrel. error reduction (red=better)")
        ax.set_xlabel('spatial frequency (cyc/px)'); ax.set_ylabel('t  (large = cleaner)')
        fig.colorbar(im, ax=ax, fraction=0.046)
        # (bottom) band-integrated gain vs t
        axb = axes[1, j - 1]
        for name, m in band.items():
            axb.plot(t, rel[:, m].mean(axis=1), marker='o', ms=3, label=name)
        axb.axhline(0, color='k', lw=0.6)
        axb.set_xlabel('t  (large = cleaner)'); axb.set_ylabel('mean rel. error reduction')
        axb.set_title(f"{labels[j]}: gain vs noise level, by band"); axb.legend(fontsize=8)
        # console summary
        print(f"\n[{labels[j]}]")
        for name, m in band.items():
            per_t = rel[:, m].mean(axis=1)
            it = int(np.argmax(per_t))
            print(f"  {name:16s}: mean={per_t.mean():+.4f}   best +{per_t[it]:+.4f} @ t={t[it]:.2f}")

    plt.tight_layout()
    fig.savefig(args.output, dpi=150, bbox_inches='tight')
    plt.close(fig)
    print(f"\nsaved {args.output}")

    # line cuts: err RAPSD vs freq at a few t (log-y), each model + signal.
    fig2, axes2 = plt.subplots(1, 3, figsize=(15, 4.2))
    for ci, tsel in enumerate(args.t_cuts):
        ti = int(np.argmin(np.abs(t - tsel)))
        ax = axes2[ci]
        for j, d in enumerate(D):
            ax.plot(kk, E[j][ti][kmask], label=labels[j], lw=1.6)
        ax.plot(kk, D[0]['signal_rapsd'][kmask], 'k--', lw=1.0, alpha=0.6, label='signal S(f)')
        ax.set_yscale('log'); ax.set_xlabel('freq (cyc/px)'); ax.set_ylabel('error power')
        ax.set_title(f't = {t[ti]:.2f}'); ax.legend(fontsize=8)
    plt.tight_layout()
    cut_path = os.path.splitext(args.output)[0] + '_cuts.png'
    fig2.savefig(cut_path, dpi=150, bbox_inches='tight')
    plt.close(fig2)
    print(f"saved {cut_path}")


# ----------------------------------------------------------------------------- #
def get_args():
    import sys
    # Mode B (compare/plot) uses a standalone parser so it needs neither main_jit
    # nor torch -- it runs on a plotting box with just numpy + matplotlib.
    if '--compare' in sys.argv:
        p = argparse.ArgumentParser(description='SiamFlow frequency analysis (compare mode).')
        p.add_argument('--compare', nargs='*', required=True,
                       help='>=2 per-model npz files; the FIRST is the baseline reference.')
        p.add_argument('--labels', nargs='*', default=None, help='display names, one per npz.')
        p.add_argument('--output', default='freq_analysis.png', help='output figure path.')
        p.add_argument('--freq_max', type=float, default=0.5, help='max freq to plot (cyc/px).')
        p.add_argument('--vlim', type=float, default=0.3, help='heatmap +/- color limit.')
        p.add_argument('--t_cuts', type=float, nargs='*', default=[0.2, 0.5, 0.8],
                       help='timesteps for the line-cut panels.')
        return p.parse_args()

    # Mode A (per-model forward): reuse the full training parser so Denoiser(args)
    # builds the exact backbone, then add the eval flags.
    from main_jit import get_args_parser
    parser = get_args_parser()
    parser.add_argument('--ckpt', default=None, help='[mode A] checkpoint-*.pth to analyze.')
    parser.add_argument('--out_npz', default='freq_model.npz', help='[mode A] output npz path.')
    # NOTE: --num_images is ALREADY defined by main_jit.get_args_parser() (default 50000);
    # re-adding it here raises argparse.ArgumentError (conflicting option string) and crashes
    # the eval at startup. Just override its default to the eval-appropriate 128 instead.
    parser.set_defaults(num_images=128)
    parser.add_argument('--num_noise', type=int, default=1, help='[mode A] noise draws per (image,t).')
    parser.add_argument('--t_grid', default='0.1,0.2,0.3,0.4,0.5,0.6,0.7,0.8,0.9',
                        help='[mode A] comma list of timesteps (large t = cleaner).')
    parser.add_argument('--use_null_class', action='store_true',
                        help='[mode A] condition on the null class (=--class_num) instead of the '
                             'true image label. Default OFF = true labels (posterior mean E[x0|z_t,y]).')
    parser.add_argument('--label', default=None, help='[mode A] name stored in the npz for plotting.')
    parser.add_argument('--no_ema', dest='use_ema', action='store_false', default=True,
                        help='use RAW (non-EMA) weights. Default uses EMA-1 (matches FID eval).')
    return parser.parse_args()


def main():
    args = get_args()
    # Mode B adds --compare to the parser; mode A (per-model, from main_jit's parser)
    # does NOT, so `args.compare` is absent there — use getattr to dispatch safely.
    if getattr(args, 'compare', None):
        assert len(args.compare) >= 2, "--compare needs >=2 npz files (first is the baseline)"
        run_compare(args)
    else:
        assert args.ckpt, "mode A needs --ckpt (or use --compare for mode B)"
        run_per_model(args)


if __name__ == '__main__':
    main()
