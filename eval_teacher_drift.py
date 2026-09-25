"""Measure how fast the alignment target's representation is still changing.

WHY THIS EXISTS
---------------
An EMA teacher changes one thing: the alignment target comes from an exponentially weighted
average of the student's past parameters instead of its current ones. It is NOT the student
delayed by a fixed number of steps -- every past state contributes, with weight decaying
geometrically -- and 1/(1-alpha) is only the effective window SCALE of that average, not a delay.
Everything else is identical to a live-self teacher (both stop-gradient, both a cleaner view,
both shallow->deep).

What that averaging costs should scale with how far the average has fallen behind the current
parameters, which in turn depends on how fast the representation is still changing. alpha is the
same on both sides of the latent/pixel comparison, so that second factor is the only thing free
to differ, and this script measures it directly.

THE TRICK THAT MAKES IT FREE
----------------------------
`teacher_net` is a submodule of the Denoiser and `util.misc.save_model` writes the whole
`state_dict`, so **every checkpoint of an EMA run already contains BOTH theta_student and the
averaged theta_teacher**. No retraining and no pairing of checkpoints -- one checkpoint per
training stage is enough.

WHAT IS REPORTED
----------------
For a grid of noise levels t, both backbones are given the SAME input (same z, same t, same
labels) and their layer-`--block` features are compared:

    drift(t) = || f(x; theta_student) - f(x; theta_teacher) ||_F / || f(x; theta_student) ||_F

plus the mean per-token cosine distance, which is what the alignment loss actually sees (the loss
is a cosine, so it is scale-invariant and the Frobenius ratio alone can mislead).

READING IT
----------
Large drift that decays slowly over training  => the lag is expensive throughout, which is the
pixel-space prediction and the reason a lagged-copy teacher loses here. Drift that collapses to
near zero early => the lag is nearly free, which is what the account claims happens in latent
space once the VAE has pre-solved most of the representation.

USAGE (single GPU). Pass the SAME model flags as the training run so Denoiser(args) builds an
identical module tree; the checkpoint's own saved args are used to cross-check and will warn on
a mismatch.

    python eval_teacher_drift.py \
        --model JiT-L/16 --img_size 256 \
        --use_cross_timestep --cross_timestep_align_layer 4 --cross_timestep_align_layer_teacher 18 \
        --cross_timestep_use_ema_teacher \
        --cross_timestep_conv_proj --cross_timestep_spatial_norm \
        --data_path imagenet/ \
        --ckpt /path/to/JiT_results/<RUN>/checkpoint-200.pth \
        --block 18 --n_images 64

NOTE: this file has been checked statically only (no torch on the authoring machine).
"""

import argparse
import os

import numpy as np
import torch
import torchvision.datasets as datasets
import torchvision.transforms as transforms

from util.crop import center_crop_arr
from main_jit import get_args_parser
from denoiser import Denoiser


def build_parser():
    # Reuse the training parser so every model-shaping flag exists and defaults match.
    parser = get_args_parser()
    parser.add_argument('--ckpt', type=str, required=True,
                        help='checkpoint-*.pth from an EMA run (it contains BOTH weight sets)')
    parser.add_argument('--block', type=int, default=18,
                        help='1-indexed block to read; use the run\'s teacher layer')
    parser.add_argument('--n_images', type=int, default=64)
    parser.add_argument('--t_grid', type=str, default='0.1,0.3,0.5,0.7,0.9',
                        help='noise levels to probe (JiT convention: t=1 is CLEAN)')
    parser.add_argument('--snr_grid', type=str, default=None,
                        help='probe at matched SNR instead of matched t; overrides --t_grid. '
                             'REQUIRED when comparing a pixel run against a latent run: the two '
                             'spaces have different signal amplitudes (ImageNet in [-1,1] has '
                             'std about 0.45-0.5, SD-VAE latents about 0.89), and with '
                             'noise_scale 1.0 on both sides that makes the SNR at a given t '
                             'differ by roughly 2x. Comparing drift at t=0.5 across the two '
                             'would not be comparing matched noise levels. Suggested grid: '
                             '0.05,0.15,0.3,0.6,1.5')
    parser.add_argument('--drift_seed', type=int, default=0)
    parser.add_argument('--noise_repeats', type=int, default=1,
                        help='If >1, also measure how much each network\'s target moves when only '
                             'the NOISE is redrawn, at the same images and the same t. Reported as '
                             'the mean pairwise cosine distance over the redraws, for the online '
                             'network and for the lagged teacher separately. This separates two '
                             'things the drift column cannot: a teacher can be far from the online '
                             'network (large drift) and still hand the student a target that barely '
                             'moves when the input noise changes. 1 keeps the original behaviour.')
    parser.add_argument('--json_out', type=str, default=None,
                        help='Also write the rows to this path as JSON. The text table is for '
                             'reading one checkpoint; the JSON is what a multi-checkpoint '
                             'trajectory plot is assembled from.')
    return parser


@torch.no_grad()
def features(net, z, t_scalar, labels, block):
    """Same capture path the training forward uses: (B, N, D) patch tokens."""
    net(z, t_scalar, labels, capture_feat_layer=block)
    return net._last_feat.float()


def main():
    args = build_parser().parse_args()
    device = torch.device(args.device if torch.cuda.is_available() else 'cpu')
    torch.manual_seed(args.drift_seed)
    np.random.seed(args.drift_seed)

    ckpt = torch.load(args.ckpt, map_location='cpu', weights_only=False)
    saved = ckpt.get('args', None)
    if saved is not None:
        for f in ('model', 'img_size', 'cross_timestep_align_layer',
                  'cross_timestep_align_layer_teacher', 'cross_timestep_conv_proj',
                  'cross_timestep_spatial_norm', 'cross_timestep_use_ema_teacher',
                  'use_latent'):
            if hasattr(saved, f) and getattr(saved, f) != getattr(args, f, None):
                print(f"  WARNING: --{f} is {getattr(args, f, None)} here but "
                      f"{getattr(saved, f)} in the checkpoint")
        if not getattr(saved, 'cross_timestep_use_ema_teacher', False):
            raise SystemExit(
                "This checkpoint is from a LIVE-SELF run: it has no teacher_net, so there is no\n"
                "lagged weight set to compare against. Point at an EMA run's checkpoint.")

    model = Denoiser(args).to(device).eval()
    if not hasattr(model, 'teacher_net'):
        raise SystemExit("Denoiser has no teacher_net — pass --cross_timestep_use_ema_teacher.")
    missing, unexpected = model.load_state_dict(ckpt['model'], strict=False)
    if missing:
        print(f"  note: {len(missing)} missing keys (first: {missing[:2]})")
    if unexpected:
        print(f"  note: {len(unexpected)} unexpected keys (first: {unexpected[:2]})")

    tf = transforms.Compose([
        transforms.Lambda(lambda im: center_crop_arr(im, args.img_size)),
        transforms.ToTensor(),
    ])
    ds = datasets.ImageFolder(os.path.join(args.data_path, 'train'), transform=tf)
    idx = np.random.RandomState(args.drift_seed).choice(len(ds), args.n_images, replace=False)
    xs, ys = zip(*[ds[int(i)] for i in idx])
    x = torch.stack(xs).to(device) * 2.0 - 1.0
    y = torch.tensor(ys, device=device)

    # LATENT CONTROL: a latent run's network eats latents, so the probe input has to go through
    # the same encoder the training loop used. Without this the drift numbers from the pixel and
    # latent runs would not be comparable -- which is the entire point of measuring both.
    if getattr(args, 'use_latent', False):
        from util import latent_vae
        x = latent_vae.encode(x, args.vae_path)
        print(f"latent probe input: {tuple(x.shape)}")

    # Signal amplitude of THIS run's data, measured rather than assumed. It differs by about 2x
    # between the two spaces (ImageNet in [-1,1] vs 0.18215-scaled SD-VAE latents), and with
    # noise_scale 1.0 on both sides that carries straight into the SNR at a given t:
    #     z = t*x + (1-t)*eps   ->   SNR(t) = (t/(1-t)) * sigma_x
    # so a t grid probes DIFFERENT noise levels in the two rows and a cross-row drift comparison
    # on it would be confounded. --snr_grid inverts the relation per run instead.
    sigma_x = x.std().item()
    if args.snr_grid:
        snrs = [float(v) for v in args.snr_grid.split(',')]
        # t/(1-t) = SNR/sigma_x  ->  t = r/(1+r)
        grid = [(s / sigma_x) / (1.0 + s / sigma_x) for s in snrs]
        labels_col, header = list(zip(snrs, grid)), 'SNR'
    else:
        grid = [float(v) for v in args.t_grid.split(',')]
        labels_col, header = list(zip(grid, grid)), 't'

    print(f"\ncheckpoint : {args.ckpt}")
    print(f"epoch      : {ckpt.get('epoch', '?')}")
    print(f"block      : {args.block}   images: {args.n_images}")
    print(f"sigma_x    : {sigma_x:.4f}"
          + ("" if args.snr_grid else
             "   (pass --snr_grid before comparing this run against one in the other space)"))
    print()
    _extra = f"{'noise spread (online)':>22} {'noise spread (teacher)':>23}" \
        if args.noise_repeats > 1 else ""
    print(f"{header:>6} {'t':>7} {'relative drift':>16} {'cosine distance':>18}{_extra}")
    print("-" * (50 + (45 if args.noise_repeats > 1 else 0)))

    def _noise_spread(feats):
        """Mean pairwise cosine distance over noise redraws. 0 = the target does not move."""
        tot, n = 0.0, 0
        for i in range(len(feats)):
            for j in range(i + 1, len(feats)):
                tot += float(1.0 - torch.nn.functional.cosine_similarity(
                    feats[i], feats[j], dim=-1).mean())
                n += 1
        return tot / max(n, 1)

    eps = torch.randn_like(x)
    rows = []
    for shown, t_val in labels_col:
        t = torch.full((x.size(0),), t_val, device=device)
        t_img = t.view(-1, 1, 1, 1)
        z = t_img * x + (1 - t_img) * eps          # JiT convention: t=1 is clean
        with torch.amp.autocast('cuda', dtype=torch.bfloat16, enabled=(device.type == 'cuda')):
            f_now = features(model.net, z, t, y, args.block)
            f_lag = features(model.teacher_net, z, t, y, args.block)
        rel = (f_now - f_lag).norm() / f_now.norm().clamp_min(1e-12)
        cos = 1.0 - torch.nn.functional.cosine_similarity(f_now, f_lag, dim=-1).mean()

        row = {'x': shown, 't': t_val, 'rel_drift': rel.item(), 'cos_dist': cos.item()}
        line = f"{shown:>6.3g} {t_val:>7.3f} {rel.item():>16.4f} {cos.item():>18.4f}"

        # Same images, same t, only the noise redrawn. Kept in a no_grad block: these are
        # extra forwards purely for measurement.
        if args.noise_repeats > 1:
            fs_now, fs_lag = [], []
            with torch.no_grad():
                for _ in range(args.noise_repeats):
                    e_k = torch.randn_like(x)
                    z_k = t_img * x + (1 - t_img) * e_k
                    with torch.amp.autocast('cuda', dtype=torch.bfloat16,
                                            enabled=(device.type == 'cuda')):
                        fs_now.append(features(model.net, z_k, t, y, args.block).float())
                        fs_lag.append(features(model.teacher_net, z_k, t, y, args.block).float())
            ns_now, ns_lag = _noise_spread(fs_now), _noise_spread(fs_lag)
            row['noise_spread_online'] = ns_now
            row['noise_spread_teacher'] = ns_lag
            line += f"{ns_now:>22.4f} {ns_lag:>23.4f}"
            del fs_now, fs_lag

        rows.append(row)
        print(line)

    m_rel = sum(r['rel_drift'] for r in rows) / len(rows)
    m_cos = sum(r['cos_dist'] for r in rows) / len(rows)
    print("-" * (50 + (45 if args.noise_repeats > 1 else 0)))
    _mean_extra = ""
    if args.noise_repeats > 1:
        m_nn = sum(r['noise_spread_online'] for r in rows) / len(rows)
        m_nl = sum(r['noise_spread_teacher'] for r in rows) / len(rows)
        _mean_extra = f"{m_nn:>22.4f} {m_nl:>23.4f}"
    print(f"{'mean':>14} {m_rel:>16.4f} {m_cos:>18.4f}{_mean_extra}")

    if args.json_out:
        import json as _json
        payload = {
            'ckpt': args.ckpt,
            'epoch': ckpt.get('epoch', None),
            'block': args.block,
            'n_images': args.n_images,
            'sigma_x': sigma_x,
            'grid': 'snr' if args.snr_grid else 't',
            'noise_repeats': args.noise_repeats,
            'ema_decay': getattr(args, 'cross_timestep_ema_decay', None),
            'mean_rel_drift': m_rel,
            'mean_cos_dist': m_cos,
            'rows': rows,
        }
        os.makedirs(os.path.dirname(os.path.abspath(args.json_out)) or '.', exist_ok=True)
        with open(args.json_out, 'w') as fh:
            _json.dump(payload, fh, indent=1)
        print(f"\nwrote {args.json_out}")

    print("\nRun this on several checkpoints of the SAME run (epoch 100, 200, ... 500 and last).")
    print("The account predicts the drift DECAYS over training, and that it stays large for")
    print("longer in pixel space than a latent model's would.")


if __name__ == '__main__':
    main()
