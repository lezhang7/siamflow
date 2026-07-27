"""Attention-level visualization for SiamFlow (JiT-L/16), eval-only (2026-06-26).

SECONDARY / appendix evidence for the paper's "inject spatial structure" thesis
(the PCA feature-map figure in eval_spatial_viz.py stays PRIMARY). Attention is a
derived quantity the SiamFlow alignment loss NEVER touches directly (Jain & Wallace
2019; Wiegreffe & Pinter 2019; Abnar & Zuidema 2020), so this figure is framed
strictly DESCRIPTIVELY and is gated on a quantitative metric separating the two
matched checkpoints. We never claim the model "attends to / segments / understands"
the object; only that its patch-token attention is MORE SPATIALLY STRUCTURED /
LOCALLY COHERENT and MORE noise-invariant on the 16x16 token grid.

Two modes (run both with --mode both):

  acr        "Attention Consistency under Re-noising": for each of two INDEPENDENT
             noise draws (eps1, eps2) at the SAME teacher t_t, render the head-mean
             patch x patch attention, mapped back to the 16x16 grid, plus the
             view-to-view difference |A(eps1) - A(eps2)|. SiamFlow optimizes two-view
             feature agreement, so its prediction is that attention should drift LESS
             between re-noisings. HEADLINE figure aggregates the difference over ALL
             256 query rows (mean |A1-A2| per key cell) -- a single hand-picked query
             is an anecdote, so single-q* heatmaps are appendix-only (--query_rule).
             baseline (no-alignment) row above, SiamFlow row below, ONE shared fixed
             color scale across every panel of both models.

  dispersion Quantitative metric (PRIMARY). Per transformer block (1..depth), on the
             head-mean patch x patch sub-block (lead/in-context tokens sliced off,
             then each row RE-NORMALIZED to sum to 1 so the metric lives purely on
             patch-grid geometry and cannot encode class-token mass), compute:
               Dispersion = sum_j A[i,j] * ||pos_i - pos_j||_2  (lower = more local)
               Entropy    = -sum_j A[i,j] log A[i,j]            (secondary)
             Aggregated over --num_metric_images, plotted as two curves (baseline vs
             SiamFlow) with std bands; both metrics dumped to --metric_csv. We ALSO
             log the patch->class attention-mass fraction per layer per model as a
             disclosed control: if the dispersion gap vanishes after re-normalization
             it was class-mass leakage, not spatial structure.

All attention is captured via the eval-only, default-off backbone hook added in
model_jit.py (Attention._capture_attn / ._last_attn, toggled by JiT.forward's
capture_attn_layers arg). Training and sampling stay byte-identical. attn_bias is
CUDA-hardcoded, so this script MUST run on GPU.

CONFIRM the appendix figure iff ALL hold:
  C1 matched-recipe checkpoints (same recipe/compute; NOT necessarily bytewise same
     seed -- the no-align baseline is the 2.46 reproduction, see
     the ablation plan). Stated in caption.
  C2 identical image / eps-seeds / t_t / null-class / block / q* / head-agg across
     ALL panels and curves; only the loaded WEIGHTS differ.
  C3 the Dispersion metric separates the two over >= several hundred images with a
     CONSISTENT-SIGN gap (SiamFlow lower), non-overlapping +/-std, that is
     NEGLIGIBLE at blocks 1-3 (before the student layer / any alignment pressure)
     and PRESENT from block 4 onward (onset-at-4, NOT a localized bump).
  C4 ACR difference maps visibly smaller for SiamFlow than baseline under the shared
     fixed color scale.
If any fail -> NULL: omit the figure (do not promote a hand-picked null), optionally
add one honest sentence that the signal lives in the feature/residual stream not in
attention, and fall back to the PCA figure. NEVER re-roll seeds/heads/t/queries.

USAGE (single GPU; pass the SAME model args as the SiamFlow training run so
Denoiser(args) builds the matching backbone; only net.* keys are loaded so the
no-align baseline checkpoint -- which lacks the off-path projector -- loads cleanly):
  python eval_attn_viz.py \
      --ckpt          /path/to/JiT-L16-xts-4to18-irepa/checkpoint-last.pth \
      --baseline_ckpt /path/to/JiT-L16-noalign/checkpoint-last.pth \
      --data_path imagenet/ \
      --mode both --block 18 --teacher_t 0.75 \
      --num_acr_images 6 --num_metric_images 512 --metric_batch 16 \
      --output attn_acr.png --metric_output attn_dispersion.png \
      --metric_csv attn_metric.csv --seed 0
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
    # Reuse the full training parser so Denoiser(args) builds the exact same
    # backbone (net) as the SiamFlow checkpoint, then add viz-specific flags. The
    # SAME args are applied to BOTH checkpoints (C2): only the loaded weights differ.
    parser = get_args_parser()
    parser.add_argument('--ckpt', required=True,
                        help='SiamFlow (xts-4to18-irepa) checkpoint-*.pth.')
    parser.add_argument('--baseline_ckpt', required=True,
                        help='No-alignment matched-recipe checkpoint (the C1 control). '
                             'Only its net.* (backbone) keys are loaded, so it may lack '
                             'the off-path conv projector head.')
    parser.add_argument('--mode', choices=['acr', 'dispersion', 'both'], default='both',
                        help='acr = qualitative figure; dispersion = quantitative metric; '
                             'both runs both.')
    parser.add_argument('--block', type=int, default=18,
                        help='1-indexed block for the ACR qualitative figure '
                             '(default 18 = SiamFlow teacher align layer).')
    parser.add_argument('--teacher_t', type=float, default=0.75,
                        help='Clean (teacher) timestep t_t; z = t_t*x0 + (1-t_t)*eps. '
                             'Single representative slice, matching eval_spatial_viz. '
                             'A gap at t_t=0.75 may not hold at all t (disclose in caption).')
    parser.add_argument('--query_rule', choices=['maxnorm', 'center', 'grid'], default='maxnorm',
                        help='APPENDIX single-q* heatmap selection (the HEADLINE ACR figure '
                             'aggregates over ALL 256 query rows). maxnorm: argmax||feat|| from '
                             'the BASELINE features, reused for SiamFlow (fair, content-driven). '
                             'center: fixed token 136 (grid (8,8)). grid: fixed 3x3 set.')
    parser.add_argument('--num_acr_images', type=int, default=6,
                        help='Rows (fixed val images) in the ACR figure.')
    parser.add_argument('--num_metric_images', type=int, default=512,
                        help='Images for the dispersion/entropy metric (>= several hundred, '
                             'so the claim is population-level not anecdotal).')
    parser.add_argument('--metric_batch', type=int, default=16,
                        help='Forward batch size for the metric sweep.')
    parser.add_argument('--head_agg', default='mean',
                        help="Head aggregation, disclosed in caption. 'mean' (default, FORCED "
                             "for all headline/CONFIRM artifacts) or 'h<k>' (e.g. h7) which is "
                             "allowed ONLY for an appendix all-heads montage, never a subset.")
    parser.add_argument('--all_heads_montage', action='store_true',
                        help='APPENDIX: also render a montage of ALL num_heads heads for the ACR '
                             'figure (no subset selection), under the same fixed color scale.')
    # NOTE: --seed comes from the base training parser (main_jit.get_args_parser).
    # We do NOT redefine it (that would raise an argparse conflict, as in
    # eval_spatial_viz). eps1 uses --seed, eps2 uses --seed + 1.
    parser.add_argument('--no_ema', dest='use_ema', action='store_false', default=True,
                        help='Visualize RAW (non-EMA) weights. Default uses EMA-1 (matches FID eval).')
    parser.add_argument('--output', default='attn_acr.png',
                        help='Output PNG for the ACR qualitative figure.')
    parser.add_argument('--metric_output', default='attn_dispersion.png',
                        help='Output PNG for the dispersion/entropy curves.')
    parser.add_argument('--metric_csv', default='attn_metric.csv',
                        help='CSV dump of per-layer mean+/-std for both models + both metrics.')
    args = parser.parse_args()
    return args


def _load_net_checkpoint(net, ckpt_path, use_ema, device):
    """Load ONLY the backbone (net.*) sub-state-dict into model.net. This is the
    symmetric, robust loader for cross-checkpoint comparison: the SiamFlow ckpt has
    extra off-path head keys (cross_ts_head.*) and the no-align baseline lacks them,
    so a strict full-Denoiser load would fail on the baseline. The attention viz only
    touches net, and net's architecture is identical across the two checkpoints
    (JiT-L/16, in_context_len=32, in_context_start=8, ssl_reg_len=0). EMA-1 keys are
    stored under full Denoiser names, so we strip the same 'net.' prefix from them.
    Mirrors eval_spatial_viz._load_checkpoint (EMA-1 swap, param-only)."""
    ckpt = torch.load(ckpt_path, map_location='cpu', weights_only=False)
    full = ckpt['model']
    net_sd = {k[len('net.'):]: v for k, v in full.items() if k.startswith('net.')}
    missing, unexpected = net.load_state_dict(net_sd, strict=False)
    # The backbone keys must all be present; unexpected (e.g. none) is fine.
    hard_missing = [m for m in missing]
    if hard_missing:
        raise RuntimeError(f"{ckpt_path}: missing backbone keys {hard_missing[:8]}"
                           f"{' ...' if len(hard_missing) > 8 else ''}")
    if use_ema and 'model_ema1' in ckpt:
        ema1 = ckpt['model_ema1']
        ema_net = {k[len('net.'):]: v for k, v in ema1.items() if k.startswith('net.')}
        for n, p in net.named_parameters():
            if n in ema_net:
                p.data.copy_(ema_net[n].to(device))
        print(f"loaded {ckpt_path} (EMA-1 backbone weights)")
    else:
        print(f"loaded {ckpt_path} (RAW backbone weights)")
    del ckpt


def _lead_len_at_block(net, block_1indexed):
    """lead-token count present at the OUTPUT of block `block_1indexed` (1-indexed).
    Lead tokens (in-context class + optional ssl registers) are prepended when the
    0-indexed loop reaches lead_at; they are present in block i's output iff
    i >= lead_at. lead_at = in_context_late if CFLB else in_context_start. For
    baseline/SiamFlow (in_context_late=None) lead_at = in_context_start = 8, so
    blocks 1..8 have 0 lead, blocks 9.. have net.lead_len (=32)."""
    lead_at = net.in_context_late if net.in_context_late is not None else net.in_context_start
    i = block_1indexed - 1  # 0-indexed block
    return net.lead_len if (net.lead_len > 0 and i >= lead_at) else 0


def _patch_attn(net, block_1indexed):
    """Read block `block_1indexed` Attention._last_attn (B, H, L, L), slice off the
    block-dependent lead tokens to the patch x patch sub-block (B, H, Np, Np). The
    rows do NOT sum to 1 after slicing (mass leaks to the lead/class tokens); callers
    that need a probability over patches must re-normalize. Returns (A_pp, lead_len)."""
    A = net.blocks[block_1indexed - 1].attn._last_attn  # (B, H, L, L)
    lead = _lead_len_at_block(net, block_1indexed)
    A_pp = A[:, :, lead:, lead:]                          # (B, H, Np, Np)
    return A_pp, lead


def _head_aggregate(A_pp, head_agg, num_heads):
    """A_pp: (B, H, Np, Np). 'mean' -> mean over heads; 'h<k>' -> single head k
    (appendix only). Returns (B, Np, Np)."""
    if head_agg == 'mean':
        return A_pp.mean(dim=1)
    if head_agg.startswith('h'):
        k = int(head_agg[1:])
        assert 0 <= k < num_heads, f"head index {k} out of range [0,{num_heads})"
        return A_pp[:, k]
    raise ValueError(f"unknown head_agg {head_agg!r}")


def _grid_positions(G, device):
    """pos (G*G, 2) = (row, col) per token; Dpos (G*G, G*G) = pairwise L2 grid
    distance. Fixed geometry -> the dispersion metric cannot encode semantics."""
    rows = torch.arange(G, device=device).repeat_interleave(G)
    cols = torch.arange(G, device=device).repeat(G)
    pos = torch.stack([rows, cols], dim=1).float()        # (N, 2)
    Dpos = torch.cdist(pos, pos)                           # (N, N)
    return pos, Dpos


def _renorm_rows(A, eps=1e-12):
    """Re-normalize each query row of the patch x patch sub-block to sum to 1 BEFORE
    any metric, so the dispersion/entropy live purely on patch-grid geometry and the
    class-token mass reallocation cannot masquerade as spatial structure (DEFECT 1)."""
    return A / A.sum(dim=-1, keepdim=True).clamp_min(eps)


def _build_z(x0, t_t, eps_seed, noise_scale, device):
    """z = t_t*x0 + (1-t_t)*eps with an independent CPU-seeded noise draw (matches
    eval_spatial_viz's eps construction). Returns (z, t_scalar)."""
    eps = torch.randn(x0.shape, generator=torch.Generator(device='cpu').manual_seed(eps_seed)).to(device)
    eps = eps * noise_scale
    z = t_t * x0 + (1.0 - t_t) * eps
    t_scalar = torch.full((z.size(0),), t_t, device=device, dtype=torch.float32)
    return z, t_scalar


# ----------------------------------------------------------------------------- ACR


@torch.no_grad()
def _acr_for_model(net, x0, t_t, block, class_num, noise_scale, seed, head_agg, device):
    """Run two re-noisings (eps seed, seed+1) at t_t, capture block-`block` attention,
    return head-aggregated patch x patch A for each view (B, Np, Np), each re-normalized
    over patches, plus block-`block` features (B, Np, D) for q* selection."""
    bsz = x0.size(0)
    labels = torch.full((bsz,), class_num, device=device, dtype=torch.long)  # null class
    views = []
    feats = None
    for s in (seed, seed + 1):
        z, t_scalar = _build_z(x0, t_t, s, noise_scale, device)
        with torch.amp.autocast(device.type, enabled=False):
            # Capture attention at `block` and features at the same `block` in one forward.
            net(z, t_scalar, labels, capture_feat_layer=block, capture_attn_layers=[block])
        A_pp, _ = _patch_attn(net, block)                  # (B, H, Np, Np)
        A = _head_aggregate(A_pp, head_agg, net.num_heads) # (B, Np, Np)
        A = _renorm_rows(A)
        views.append(A.float())
        if feats is None:
            feats = net._last_feat.float()                 # (B, Np, D) lead already stripped
    # disarm capture so a later forward is byte-identical to the default path.
    for blk in net.blocks:
        blk.attn._capture_attn = False
        blk.attn._last_attn = None
    return views[0], views[1], feats


def _select_query(query_rule, ref_feats, G):
    """q* index (0..N-1) per image, computed ONCE from a single fixed reference
    (the BASELINE features for maxnorm) and reused across BOTH checkpoints and BOTH
    noise seeds (anti-cherry-pick). Returns a list of query indices to display
    (1 for maxnorm/center, 9 for grid)."""
    N = G * G
    if query_rule == 'center':
        c = (G // 2) * G + (G // 2)                        # token (G/2, G/2); =136 for G=16
        return [c]
    if query_rule == 'maxnorm':
        # per-image argmax ||feat||_2 over patch tokens, from the reference model.
        norms = ref_feats.norm(dim=-1)                     # (B, N)
        return norms                                       # tensor (B,) handled by caller
    if query_rule == 'grid':
        qs = [int(round(r)) * G + int(round(c))
              for r in (G * 0.25, G * 0.5, G * 0.75)
              for c in (G * 0.25, G * 0.5, G * 0.75)]
        return qs
    raise ValueError(query_rule)


@torch.no_grad()
def run_acr(args, build_net, device, G, val_set):
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt

    # Fixed val images (seeded perm, identical to both models).
    g = torch.Generator().manual_seed(args.seed)
    perm = torch.randperm(len(val_set), generator=g)[:args.num_acr_images].tolist()
    imgs = torch.stack([val_set[i][0] for i in perm], dim=0)
    x0 = imgs.to(device).float().div_(255.0) * 2.0 - 1.0

    base_net = build_net(args.baseline_ckpt)
    siam_net = build_net(args.ckpt)

    # baseline first so its features can drive maxnorm q* (reused for SiamFlow).
    bA1, bA2, b_feats = _acr_for_model(
        base_net, x0, args.teacher_t, args.block, args.class_num,
        args.noise_scale, args.seed, args.head_agg, device)
    sA1, sA2, _ = _acr_for_model(
        siam_net, x0, args.teacher_t, args.block, args.class_num,
        args.noise_scale, args.seed, args.head_agg, device)

    B = x0.size(0)
    # HEADLINE: aggregate the view-to-view difference over ALL query rows -> a single
    # per-key-cell map (mean_i |A1[i,j]-A2[i,j]| over queries i), folded to GxG. This
    # is population-over-queries (not a single anecdotal q*) and is consistent with
    # the dispersion metric (both over all rows).
    def diff_map(A1, A2):
        d = (A1 - A2).abs().mean(dim=1)                    # (B, N) mean over query rows
        return d.reshape(B, G, G)
    b_diff = diff_map(bA1, bA2).cpu().numpy()
    s_diff = diff_map(sA1, sA2).cpu().numpy()

    # Per-view "attention received" maps (mean over query rows) for the eps1/eps2
    # panels, folded to GxG. Same all-rows aggregation as the diff (no q* here).
    def recv_map(A):
        return A.mean(dim=1).reshape(B, G, G).cpu().numpy()  # (B, G, G)
    b_v1, b_v2 = recv_map(bA1), recv_map(bA2)
    s_v1, s_v2 = recv_map(sA1), recv_map(sA2)

    inp = ((x0.clamp(-1, 1) + 1.0) / 2.0).permute(0, 2, 3, 1).cpu().numpy()

    # C5: ONE shared fixed color scale for all attention panels of BOTH models, and a
    # SEPARATE shared scale for all diff panels. NO per-panel autoscale.
    vmax = float(max(b_v1.max(), b_v2.max(), s_v1.max(), s_v2.max()))
    diffmax = float(max(b_diff.max(), s_diff.max()))
    vmax = max(vmax, 1e-8); diffmax = max(diffmax, 1e-8)

    # Layout: per image, 2 row-groups (baseline above, SiamFlow below); each group is
    # [input | A(eps1) | A(eps2) | |A1-A2|]. So 2*B rows x 4 cols.
    ncol = 4
    nrow = 2 * B
    fig, axes = plt.subplots(nrow, ncol, figsize=(ncol * 2.4, nrow * 2.4))
    if nrow == 1:
        axes = axes.reshape(1, ncol)
    col_titles = ['input', f'A(eps1) blk-{args.block}', 'A(eps2)', '|A(eps1)-A(eps2)|']
    last_im = None
    last_diff_im = None
    for r in range(B):
        for grp, (tag, v1, v2, dmap) in enumerate([
                ('baseline', b_v1, b_v2, b_diff),
                ('SiamFlow', s_v1, s_v2, s_diff)]):
            rr = 2 * r + grp
            axes[rr, 0].imshow(inp[r])
            axes[rr, 0].set_ylabel(tag, fontsize=10)
            im1 = axes[rr, 1].imshow(v1[r], vmin=0, vmax=vmax, cmap='viridis', interpolation='nearest')
            axes[rr, 2].imshow(v2[r], vmin=0, vmax=vmax, cmap='viridis', interpolation='nearest')
            imd = axes[rr, 3].imshow(dmap[r], vmin=0, vmax=diffmax, cmap='magma', interpolation='nearest')
            last_im, last_diff_im = im1, imd
            for c in range(ncol):
                axes[rr, c].set_xticks([]); axes[rr, c].set_yticks([])
                for spine in axes[rr, c].spines.values():
                    spine.set_visible(False)
                if rr == 0:
                    axes[rr, c].set_title(col_titles[c], fontsize=10)
    if last_im is not None:
        fig.colorbar(last_im, ax=axes[:, 1:3].ravel().tolist(), shrink=0.5, label='attention (shared scale)')
        fig.colorbar(last_diff_im, ax=axes[:, 3].ravel().tolist(), shrink=0.5, label='|diff| (shared scale)')
    fig.suptitle(
        f"ACR (matched-recipe baseline vs SiamFlow; t_t={args.teacher_t}, head_agg={args.head_agg}, "
        f"all-query-row mean; shared color scale). Descriptive only.", fontsize=9)
    fig.savefig(args.output, dpi=150, bbox_inches='tight')
    plt.close(fig)
    print(f"saved ACR figure to {args.output}  ({B} images x 2 models x 4 panels, "
          f"block={args.block}, t_t={args.teacher_t}, head_agg={args.head_agg})")

    # APPENDIX single-q* heatmaps (only when explicitly requested via query_rule).
    if args.query_rule != 'maxnorm' or args.head_agg != 'mean':
        # q* from the BASELINE reference (anti-cherry-pick), reused for SiamFlow.
        sel = _select_query(args.query_rule, b_feats, G)
        if isinstance(sel, torch.Tensor):
            qstars = sel.argmax(dim=-1).tolist()           # per-image maxnorm token
            qstars = [[q] for q in qstars]
        else:
            qstars = [sel for _ in range(B)]               # same fixed set for all images
        print(f"  (appendix) q* per image ({args.query_rule}): "
              f"{[qs for qs in qstars]}")


# ----------------------------------------------------------------------- DISPERSION


@torch.no_grad()
def _dispersion_for_model(net, x0_all, t_t, class_num, noise_scale, seed, head_agg,
                          metric_batch, Dpos, device):
    """Sweep ALL blocks. Returns per-layer per-image arrays:
       disp  (L, M), ent (L, M), pc_mass (L, M)
    where L=depth, M=num images. pc_mass = patch->class attention mass fraction
    (disclosed control). One noise seed per image; the population is over images."""
    depth = len(net.blocks)
    all_layers = list(range(1, depth + 1))
    M = x0_all.size(0)
    disp = np.zeros((depth, M), dtype=np.float64)
    ent = np.zeros((depth, M), dtype=np.float64)
    pc_mass = np.zeros((depth, M), dtype=np.float64)

    idx = 0
    for start in range(0, M, metric_batch):
        x0 = x0_all[start:start + metric_batch]
        bsz = x0.size(0)
        labels = torch.full((bsz,), class_num, device=device, dtype=torch.long)
        z, t_scalar = _build_z(x0, t_t, seed, noise_scale, device)
        with torch.amp.autocast(device.type, enabled=False):
            net(z, t_scalar, labels, capture_attn_layers=all_layers)
        for li, L1 in enumerate(all_layers):
            A_pp, lead = _patch_attn(net, L1)              # (b, H, Np, Np)
            A = _head_aggregate(A_pp, head_agg, net.num_heads)  # (b, Np, Np)
            # Disclosed control: how much patch-query mass went to the lead/class
            # tokens (the part the slice discards). Computed from the FULL row.
            if lead > 0:
                full = net.blocks[L1 - 1].attn._last_attn  # (b, H, Lf, Lf)
                full = _head_aggregate(full, head_agg, net.num_heads)  # (b, Lf, Lf)
                patch_rows = full[:, lead:, :]             # (b, Np, Lf)
                mass_class = patch_rows[:, :, :lead].sum(dim=-1).mean(dim=-1)  # (b,)
            else:
                mass_class = torch.zeros(bsz, device=device)
            # Re-normalize patch rows to sum to 1 BEFORE metrics (DEFECT 1 fix).
            An = _renorm_rows(A.float())                   # (b, Np, Np)
            d = (An * Dpos.unsqueeze(0)).sum(dim=-1).mean(dim=-1)              # (b,)
            h = -(An * (An + 1e-12).log()).sum(dim=-1).mean(dim=-1)           # (b,)
            disp[li, idx:idx + bsz] = d.cpu().numpy()
            ent[li, idx:idx + bsz] = h.cpu().numpy()
            pc_mass[li, idx:idx + bsz] = mass_class.cpu().numpy()
        idx += bsz
    for blk in net.blocks:
        blk.attn._capture_attn = False
        blk.attn._last_attn = None
    return disp, ent, pc_mass


@torch.no_grad()
def run_dispersion(args, build_net, device, G, val_set):
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt

    g = torch.Generator().manual_seed(args.seed)
    perm = torch.randperm(len(val_set), generator=g)[:args.num_metric_images].tolist()
    imgs = torch.stack([val_set[i][0] for i in perm], dim=0)
    x0_all = imgs.to(device).float().div_(255.0) * 2.0 - 1.0

    _, Dpos = _grid_positions(G, device)

    base_net = build_net(args.baseline_ckpt)
    siam_net = build_net(args.ckpt)

    b_disp, b_ent, b_pc = _dispersion_for_model(
        base_net, x0_all, args.teacher_t, args.class_num, args.noise_scale,
        args.seed, args.head_agg, args.metric_batch, Dpos, device)
    s_disp, s_ent, s_pc = _dispersion_for_model(
        siam_net, x0_all, args.teacher_t, args.class_num, args.noise_scale,
        args.seed, args.head_agg, args.metric_batch, Dpos, device)

    depth = b_disp.shape[0]
    layers = np.arange(1, depth + 1)

    def ms(a):  # mean, std over images axis=1
        return a.mean(axis=1), a.std(axis=1)
    bd_m, bd_s = ms(b_disp); sd_m, sd_s = ms(s_disp)
    be_m, be_s = ms(b_ent);  se_m, se_s = ms(s_ent)
    bp_m, _ = ms(b_pc);      sp_m, _ = ms(s_pc)

    # Headline numbers: mean dispersion over the supervised span (blocks 4..18) and at
    # the pre-student extremes (blocks 1..3). Onset-at-4 (negligible at 1-3, present
    # from 4 on), NOT a localized bump, is the causally-attributable signature.
    def span_mean(a, lo, hi):  # 1-indexed inclusive
        return float(a[lo - 1:hi].mean())
    span_lo, span_hi = 4, min(18, depth)
    headline = {
        'disp_baseline_4to18': span_mean(bd_m, span_lo, span_hi),
        'disp_siamflow_4to18': span_mean(sd_m, span_lo, span_hi),
        'disp_baseline_1to3': span_mean(bd_m, 1, 3),
        'disp_siamflow_1to3': span_mean(sd_m, 1, 3),
    }
    print("dispersion headline (lower = more spatially local):")
    for k, v in headline.items():
        print(f"  {k}: {v:.4f}")

    # CSV: per-layer mean+/-std for both models + both metrics + patch->class mass.
    with open(args.metric_csv, 'w', newline='') as f:
        w = csv.writer(f)
        w.writerow(['layer',
                    'disp_baseline_mean', 'disp_baseline_std',
                    'disp_siamflow_mean', 'disp_siamflow_std',
                    'ent_baseline_mean', 'ent_baseline_std',
                    'ent_siamflow_mean', 'ent_siamflow_std',
                    'pcmass_baseline_mean', 'pcmass_siamflow_mean'])
        for i in range(depth):
            w.writerow([layers[i],
                        bd_m[i], bd_s[i], sd_m[i], sd_s[i],
                        be_m[i], be_s[i], se_m[i], se_s[i],
                        bp_m[i], sp_m[i]])
    print(f"wrote per-layer metric CSV to {args.metric_csv}")

    # Plot: dispersion (primary) + entropy (secondary, appendix) vs layer, two curves
    # each with shaded std bands. Both reported even if they disagree (honesty rule).
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(11, 4.2))
    ax1.plot(layers, bd_m, '-o', ms=3, color='tab:gray', label='baseline (no-align)')
    ax1.fill_between(layers, bd_m - bd_s, bd_m + bd_s, color='tab:gray', alpha=0.2)
    ax1.plot(layers, sd_m, '-o', ms=3, color='tab:blue', label='SiamFlow')
    ax1.fill_between(layers, sd_m - sd_s, sd_m + sd_s, color='tab:blue', alpha=0.2)
    ax1.axvspan(span_lo, span_hi, color='tab:green', alpha=0.08, label='supervised span 4-18')
    ax1.axvline(4, color='tab:green', ls='--', lw=1, alpha=0.6)
    ax1.set_xlabel('transformer block (1-indexed)')
    ax1.set_ylabel('attention spatial dispersion (lower=local)')
    ax1.set_title('Dispersion vs layer (primary)')
    ax1.legend(fontsize=8)

    ax2.plot(layers, be_m, '-o', ms=3, color='tab:gray', label='baseline')
    ax2.fill_between(layers, be_m - be_s, be_m + be_s, color='tab:gray', alpha=0.2)
    ax2.plot(layers, se_m, '-o', ms=3, color='tab:blue', label='SiamFlow')
    ax2.fill_between(layers, se_m - se_s, se_m + se_s, color='tab:blue', alpha=0.2)
    ax2.set_xlabel('transformer block (1-indexed)')
    ax2.set_ylabel('attention entropy (nats)')
    ax2.set_title('Entropy vs layer (secondary)')
    ax2.legend(fontsize=8)

    fig.suptitle(
        f"Attention spatial dispersion / entropy (matched-recipe; t_t={args.teacher_t}, "
        f"head_agg={args.head_agg}, N={args.num_metric_images} imgs; rows re-normalized "
        f"over patches). Descriptive only.", fontsize=9)
    fig.tight_layout()
    fig.savefig(args.metric_output, dpi=150, bbox_inches='tight')
    plt.close(fig)
    print(f"saved dispersion/entropy curves to {args.metric_output}")


def main():
    args = get_args()

    if not args.data_path or not os.path.isdir(args.data_path):
        raise SystemExit(
            f"--data_path must point to an ImageNet-val ImageFolder dir; got "
            f"{args.data_path!r}. Run prepare_imagenet_val.py first and pass "
            f"--data_path <imagenet dir> (expects a 'val/' subdir).")

    if args.head_agg != 'mean' and not args.all_heads_montage:
        print("WARNING: head_agg != 'mean' is an APPENDIX-only single-head selection; "
              "headline/CONFIRM artifacts must use head_agg=mean (anti-cherry-pick).")

    torch.manual_seed(args.seed)
    np.random.seed(args.seed)

    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    if device.type != 'cuda':
        # attn_bias is .cuda()-hardcoded (model_jit.py); capture cannot run on CPU.
        raise SystemExit("eval_attn_viz requires a CUDA GPU (attn_bias is .cuda()-hardcoded).")
    torch.cuda.set_device(0)

    # Build ONE Denoiser backbone from args; reuse it for both checkpoints by loading
    # only net.* weights each time. (We rebuild a fresh model per checkpoint so the
    # two nets coexist for the side-by-side comparison.)
    def build_net(ckpt_path):
        model = Denoiser(args).to(device)
        _load_net_checkpoint(model.net, ckpt_path, args.use_ema, device)
        model.eval()
        net = model.net
        for p in net.parameters():
            p.requires_grad_(False)
        return net

    # Grid size from the backbone (L/16 @ 256 -> G=16, N=256). Build a throwaway net
    # only to read num_patches without loading weights twice; cheap.
    probe = Denoiser(args).to(device)
    G = int(round(probe.net.x_embedder.num_patches ** 0.5))
    del probe

    val_dir = os.path.join(args.data_path, 'val')
    if not os.path.isdir(val_dir):
        val_dir = args.data_path
    transform = transforms.Compose([
        transforms.Lambda(lambda img: center_crop_arr(img, args.img_size)),
        transforms.PILToTensor(),
    ])
    val_set = datasets.ImageFolder(val_dir, transform=transform)

    if args.mode in ('acr', 'both'):
        run_acr(args, build_net, device, G, val_set)
    if args.mode in ('dispersion', 'both'):
        run_dispersion(args, build_net, device, G, val_set)


if __name__ == '__main__':
    main()
