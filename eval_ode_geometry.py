"""ODE-geometry diagnostic for the cross-timestep alignment mechanism (2026-06-07).

Answers WHY shallow-noisy -> deep-clean alignment lowers JiT FID, by distinguishing
H1 (consistency regularizer that STRAIGHTENS the velocity field -> smaller sampling
discretization error) from a fixed-point/score effect (alignment moves WHERE the ODE
lands, not integration robustness).

Two metrics, per checkpoint, eval-only (NO training):
  1. per-model SELF-DISPLACEMENT  D_NFE = mean_img || x(NFE) - x(ref) ||,
     each model vs its OWN near-exact (Euler, --geom_ref_nfe) solve from the SAME
     initial noise + labels. Subtracting the model's own fixed point removes the
     "better generator" confound, so D_NFE measures ONLY integration robustness.
  2. rectified-flow STRAIGHTNESS at cfg=1.0 (the raw learned field):
     S = mean_t || v(z_t,t) - (x_ref - z_T) ||^2 / ||x_ref - z_T||^2  along the
     reference rollout (1 = maximally curved per unit displacement, 0 = perfectly
     straight). Computed at cfg=1.0 (mandatory; raw field) and also at --cfg.

FALSIFIABLE SIGNATURE (run for 4to18 / 6to16 / baseline / sym-12):
  H1 CONFIRMED iff (a) 4to18 has materially SMALLER D_NFE at low NFE than baseline,
  AND (b) cfg=1.0 straightness orders 4to18 < 6to16 < baseline << sym-12 with the
  4to18-vs-baseline gap exceeding the multi-seed scatter.
  H1 REFUTED iff D_NFE is similar across models while their high-NFE FID differs
  (they differ in WHERE the fixed point sits -> redirect to geometry/architecture).

USAGE (run once PER checkpoint, with the SAME model args as that run so Denoiser(args)
matches the saved state_dict):
  python eval_ode_geometry.py --model JiT-L/16 --img_size 256 \
      --use_cross_timestep --cross_timestep_align_layer 4 --cross_timestep_align_layer_teacher 18 \
      --resume <ckpt_dir> --cfg 2.4 --interval_min 0.1 --interval_max 1.0 \
      --geom_n_images 32 --geom_n_seeds 3 --geom_nfe_list 2,4,6,8,12 --geom_ref_nfe 100
  (baseline: omit --use_cross_timestep. sym-12: --cross_timestep_align_layer 12 --cross_timestep_align_layer_teacher 12.)
"""

import argparse
import json
import os

import numpy as np
import torch

from main_jit import get_args_parser
from denoiser import Denoiser


@torch.no_grad()
def _euler_rollout(model, z_T, labels, nfe, cfg, want_v=False):
    """Euler-integrate the (cfg-scaled) velocity field from t=0 (noise) to t=1 (clean),
    starting from a FIXED z_T. Returns the final sample and (optionally) the per-step
    velocities + dt for straightness."""
    model.cfg_scale = cfg
    device = z_T.device
    bsz = z_T.size(0)
    ts = torch.linspace(0.0, 1.0, nfe + 1, device=device)
    z = z_T.clone()
    vs = []
    for i in range(nfe):
        t = ts[i].view(1, *([1] * (z.ndim - 1))).expand(bsz, *([1] * (z.ndim - 1)))
        t_next = ts[i + 1].view(1, *([1] * (z.ndim - 1))).expand(bsz, *([1] * (z.ndim - 1)))
        v = model._forward_sample(z, t, labels)
        if want_v:
            vs.append(v)
        z = z + (t_next - t) * v
    return z, vs


@torch.no_grad()
def run(model, args, device):
    nfe_list = [int(x) for x in args.geom_nfe_list.split(',')]
    ref_nfe = args.geom_ref_nfe
    n = args.geom_n_images
    # self-displacement at the eval cfg; straightness at cfg=1.0 (raw field) + eval cfg.
    disp = {nfe: [] for nfe in nfe_list}
    straight_raw, straight_cfg = [], []

    for seed in range(args.geom_n_seeds):
        g = torch.Generator(device=device).manual_seed(1234 + seed)
        labels = torch.randint(0, args.class_num, (n,), generator=g, device=device)
        z_T = args.noise_scale * torch.randn(n, 3, args.img_size, args.img_size,
                                             generator=g, device=device)
        with torch.amp.autocast('cuda', dtype=torch.bfloat16):
            # near-exact reference (eval cfg) for self-displacement
            x_ref, _ = _euler_rollout(model, z_T, labels, ref_nfe, args.cfg, want_v=False)
            for nfe in nfe_list:
                x_nfe, _ = _euler_rollout(model, z_T, labels, nfe, args.cfg)
                d = (x_nfe.float() - x_ref.float()).flatten(1).norm(dim=1).mean().item()
                disp[nfe].append(d)
            # straightness along a reference rollout; target velocity = x1 - x0 = x_ref - z_T
            for cfg, bucket in [(1.0, straight_raw), (args.cfg, straight_cfg)]:
                _, vs = _euler_rollout(model, z_T, labels, ref_nfe, cfg, want_v=True)
                delta = (x_ref.float() - z_T.float())                      # net displacement
                denom = delta.flatten(1).pow(2).sum(dim=1).clamp_min(1e-8)  # (n,)
                num = torch.stack([(v.float() - delta).flatten(1).pow(2).sum(dim=1) for v in vs], 0).mean(0)
                bucket.append((num / denom).mean().item())

    def ms(xs):
        t = torch.tensor(xs)
        return t.mean().item(), (t.std().item() if len(xs) > 1 else 0.0)

    tag = os.path.basename(os.path.normpath(args.resume)) or 'model'
    print(f"\n==== ODE geometry: {tag} (cfg={args.cfg}, ref_nfe={ref_nfe}, n={n}x{args.geom_n_seeds}seeds) ====")
    print("self-displacement D_NFE (mean +/- std over seeds):")
    for nfe in nfe_list:
        m, s = ms(disp[nfe])
        print(f"   NFE={nfe:3d}:  {m:.3f} +/- {s:.3f}")
    sr_m, sr_s = ms(straight_raw); sc_m, sc_s = ms(straight_cfg)
    print(f"straightness S  cfg=1.0: {sr_m:.4f} +/- {sr_s:.4f}   cfg={args.cfg}: {sc_m:.4f} +/- {sc_s:.4f}")
    print("(compare across checkpoints: H1 => 4to18 has the SMALLEST low-NFE D_NFE and SMALLEST cfg=1.0 S)")

    # persist per-model geometry to disk (the analysis is otherwise stdout-only).
    # label overrides the resume-dir tag when set.
    out = getattr(args, 'geom_out', '') or ''
    if out:
        label = getattr(args, 'geom_label', '') or tag
        disp_mean = {int(nfe): ms(disp[nfe])[0] for nfe in nfe_list}
        disp_std = {int(nfe): ms(disp[nfe])[1] for nfe in nfe_list}
        summary = {
            'label': label,
            'resume': args.resume,
            'cfg': args.cfg,
            'ref_nfe': ref_nfe,
            'n_images': n,
            'n_seeds': args.geom_n_seeds,
            'nfe_list': nfe_list,
            'disp_mean': disp_mean,
            'disp_std': disp_std,
            'straightness_raw_cfg1_mean': sr_m,
            'straightness_raw_cfg1_std': sr_s,
            'straightness_cfg_mean': sc_m,
            'straightness_cfg_std': sc_s,
        }
        os.makedirs(os.path.dirname(os.path.abspath(out)) or '.', exist_ok=True)
        with open(out, 'w') as f:
            json.dump(summary, f, indent=2)
        npz_path = os.path.splitext(out)[0] + '.npz'
        np.savez(
            npz_path,
            label=label,
            nfe_list=np.array(nfe_list),
            disp_raw=np.array([disp[nfe] for nfe in nfe_list]),   # (n_nfe, n_seeds)
            straight_raw=np.array(straight_raw),                  # (n_seeds,)
            straight_cfg=np.array(straight_cfg),                  # (n_seeds,)
        )
        print(f"wrote {out} and {npz_path}")


def main():
    parser = get_args_parser()
    parser.add_argument('--geom_n_images', type=int, default=32)
    parser.add_argument('--geom_n_seeds', type=int, default=3)
    parser.add_argument('--geom_nfe_list', type=str, default='2,4,6,8,12')
    parser.add_argument('--geom_ref_nfe', type=int, default=100)
    parser.add_argument('--geom_out', type=str, default='',
                        help='If set, write a per-model geometry summary JSON here (and a '
                             'sibling .npz with the raw per-seed arrays).')
    parser.add_argument('--geom_label', type=str, default='',
                        help='Label stored in the output files; defaults to the resume-dir name.')
    args = parser.parse_args()

    device = torch.device('cuda')
    torch.cuda.set_device(0)
    model = Denoiser(args).to(device)

    ckpt_path = os.path.join(args.resume, 'checkpoint-last.pth')
    ckpt = torch.load(ckpt_path, map_location='cpu', weights_only=False)
    model.load_state_dict(ckpt['model'])
    # swap in EMA-1 weights (the snapshot used for FID), mirroring engine_jit.evaluate.
    ema1 = ckpt['model_ema1']                       # dict {param_name: tensor}
    sd = model.state_dict()
    for name, _ in model.named_parameters():
        sd[name] = ema1[name]
    model.load_state_dict(sd)
    model.eval()
    print(f"loaded {ckpt_path} (EMA-1)")

    run(model, args, device)


if __name__ == '__main__':
    main()
