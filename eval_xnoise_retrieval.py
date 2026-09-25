"""Cross-noise image-instance retrieval: does the backbone keep image identity across noise?

THE QUESTION
------------
Two independently noised views of the SAME clean image. Take one as a query and ask whether the
nearest neighbour among 1024 candidates -- one per distinct image, each noised independently -- is
the view of that same image. Recall@1 and Recall@5 then measure how much of the image's identity
the intermediate representation retains when the noise changes.

WHY NOT A CONSISTENCY SCORE
---------------------------
A network that maps every image to one vector scores perfectly on any "same image stays similar"
measure. Retrieval against other images cannot be won that way, and the effective rank reported
alongside it makes a collapsed representation visible directly.

THE t CONVENTION, WHICH IS INVERTED HERE
----------------------------------------
This codebase uses z = t*x + (1-t)*eps, so **t = 1 is CLEAN and t = 0 is pure noise**. The t grid
below therefore runs from nearly-pure-noise (0.1) to nearly-clean (0.9). Read the axes that way;
"higher t" is LESS noise, not more.

DEFINITIONS, all fixed before running
-------------------------------------
candidate set   N distinct images, one candidate each, the query's own image included.
correct match   the candidate from the same original image. Other images of the same class
                remain negatives -- this measures instance identity, not class.
features        backbone tokens at `--blocks`, taken BEFORE the projector, mean-pooled over the
                spatial tokens, then L2-normalised. Ranking by cosine similarity.
independence    the query view and the candidate view of the same image use INDEPENDENT noise
                draws, including when t_q == t_k.
conditioning    the null class token (index num_classes, the same one the sampler's
                unconditional branch uses), so a shared class label cannot help retrieval.
effective rank  participation ratio of the covariance eigenvalues of the L2-NORMALISED pooled
                features, mean-centred first: (sum lambda)^2 / sum lambda^2. Same FORMULA as
                proj_eff_rank in denoiser.py, but a different measurement object -- pooled
                backbone features here, projector output there -- so the two values are NOT
                comparable. Reported on the candidate views.
weights         by default the SAMPLING EMA parameters, the set engine_jit.evaluate measures FID
                on. Retrieval on the training parameters describes a different network.

WHAT IT CANNOT DO
-----------------
It cannot show that semantic quality improved, and it cannot explain an FID difference. It answers
only whether cross-noise instance identity is better retained, and at which depths and noise levels.

USAGE (single GPU). Pass the same model flags as the training run.
    python eval_xnoise_retrieval.py --model JiT-L/16 --img_size 256 \
        --use_cross_timestep --cross_timestep_align_layer 4 \
        --cross_timestep_align_layer_teacher 18 \
        --cross_timestep_conv_proj --cross_timestep_spatial_norm \
        --ckpt .../checkpoint-500.pth --data_path imagenet/ \
        --blocks 4,12,18,24 --t_grid 0.1,0.3,0.5,0.7,0.9 --n_images 1024
"""
import argparse
import json
import os

import numpy as np
import torch
import torchvision.datasets as datasets
import torchvision.transforms as transforms

from util.crop import center_crop_arr
from main_jit import get_args_parser
from denoiser import Denoiser


def build_parser():
    p = get_args_parser()
    p.add_argument('--ckpt', type=str, required=True)
    p.add_argument('--blocks', type=str, default='4,12,18,24',
                   help='1-indexed blocks to read, comma separated')
    p.add_argument('--t_grid', type=str, default='0.1,0.3,0.5,0.7,0.9',
                   help='JiT convention: t=1 is CLEAN, t=0 is pure noise')
    p.add_argument('--n_images', type=int, default=1024,
                   help='candidate-set size; random Recall@1 is 1/n_images')
    p.add_argument('--feat_batch', type=int, default=64)
    p.add_argument('--retr_seed', type=int, default=0,
                   help='fixes the image subset AND both noise draws, so every model sees '
                        'identical inputs')
    p.add_argument('--json_out', type=str, default=None)
    p.add_argument('--tag', type=str, default='arm')
    p.add_argument('--center_mode', choices=['none', 'per_t'], default='none',
                   help="Post-hoc robustness check. 'per_t' subtracts a per-noise-level mean before "
                        "L2 normalising -- the query set's own mean from the queries and the "
                        "candidate set's own mean from the candidates, so no information crosses "
                        "between them. It tests whether the arm ordering rides on a global mean "
                        "direction. 'none' is the primary result; a 'per_t' number must never be "
                        "promoted to the headline after the fact.")
    p.add_argument('--conditioning', choices=['null', 'real'], default='null',
                   help="'null' uses the unconditional class token so a shared label cannot help "
                        "retrieval, and is the primary setting. 'real' passes each image's true "
                        "label; every arm gets the same labels. Reported as a sensitivity check.")
    p.add_argument('--weights', choices=['ema', 'raw'], default='ema',
                   help="Which weight set to measure. 'ema' loads the SAMPLING EMA parameters the "
                        "same way engine_jit.evaluate does (ema_params1 written over the "
                        "state_dict, engine_jit.py:449-453), so retrieval and FID describe the "
                        "same network. 'raw' measures the training parameters instead and is kept "
                        "only because the first round used them; the two are different networks "
                        "and their numbers must not be mixed in one table.")
    return p


def effective_rank(feats: torch.Tensor) -> float:
    """Participation ratio of the covariance spectrum of already-L2-normalised, then mean-centred
    features. Same formula as denoiser.py's proj_eff_rank, different measurement object."""
    x = feats.float()
    x = x - x.mean(dim=0, keepdim=True)
    cov = (x.T @ x) / max(1, x.size(0) - 1)
    lam = torch.linalg.eigvalsh(cov).clamp_min(0)
    s1, s2 = lam.sum(), lam.pow(2).sum()
    return float((s1 ** 2) / (s2 + 1e-12))


@torch.no_grad()
def pooled_features(model, x, t_val, blocks, labels, batch, center_mode='none'):
    """Mean-pooled backbone features at several blocks for one noise draw, L2-normalised.

    center_mode='per_t' subtracts this view's OWN mean over images before normalising. Queries and
    candidates are separate calls, so each subtracts its own mean and nothing crosses between them.
    """
    raw = {b: [] for b in blocks}
    for i in range(0, x.size(0), batch):
        xb = x[i:i + batch]
        t = torch.full((xb.size(0),), t_val, device=xb.device)
        tv = t.view(-1, *([1] * (xb.ndim - 1)))
        eps = torch.randn_like(xb)
        z = tv * xb + (1 - tv) * eps            # t=1 clean, t=0 pure noise
        yb = labels[i:i + xb.size(0)]
        with torch.amp.autocast('cuda', dtype=torch.bfloat16,
                                enabled=(xb.device.type == 'cuda')):
            model.net(z, t, yb, capture_feat_layers=blocks)
        for b in blocks:
            raw[b].append(model.net._last_feats[b].float().mean(dim=1))   # before the projector
    out = {}
    for b in blocks:
        f = torch.cat(raw[b], 0)
        if center_mode == 'per_t':
            f = f - f.mean(dim=0, keepdim=True)
        out[b] = torch.nn.functional.normalize(f, dim=-1)
    return out


def main():
    args = build_parser().parse_args()
    device = torch.device(args.device if torch.cuda.is_available() else 'cpu')
    blocks = [int(v) for v in args.blocks.split(',')]
    tgrid = [float(v) for v in args.t_grid.split(',')]

    ckpt = torch.load(args.ckpt, map_location='cpu', weights_only=False)
    model = Denoiser(args).to(device).eval()
    missing, unexpected = model.load_state_dict(ckpt['model'], strict=False)
    # A silently partial load would make every number below describe a half-initialised network.
    if missing:
        raise SystemExit(f'FATAL: {len(missing)} missing keys when loading {args.ckpt} '
                         f'(first: {missing[:3]}). Refusing to measure a partially loaded model.')
    if unexpected:
        print(f'  note: {len(unexpected)} unexpected keys (first: {unexpected[:2]})')

    # Match the network that FID is measured on. engine_jit.evaluate writes ema_params1 over the
    # state_dict before sampling, so the FID in this project describes the EMA weights, not the
    # training weights. Retrieval has to use the same set or the two cannot be compared.
    if args.weights == 'ema':
        if 'model_ema1' not in ckpt:
            raise SystemExit('FATAL: --weights ema but the checkpoint has no model_ema1.')
        sd = model.state_dict()
        ema_sd = {k: v for k, v in sd.items()}
        src = ckpt['model_ema1']
        n_swapped = 0
        for name, _ in model.named_parameters():
            if name in src:
                ema_sd[name] = src[name]
                n_swapped += 1
        if n_swapped == 0:
            raise SystemExit('FATAL: model_ema1 matched no parameter name; refusing to proceed.')
        model.load_state_dict(ema_sd)
        print(f'  weights: SAMPLING EMA (ema_params1), {n_swapped} tensors swapped in')
    else:
        print('  weights: RAW training parameters (appendix only; not the network FID describes)')

    # Prefer the validation split; fall back to a held-out tail of train and SAY SO, because a
    # retrieval number measured on training images is a different claim.
    val_dir = os.path.join(args.data_path, 'val')
    src, source_name = None, None
    tf = transforms.Compose([
        transforms.Lambda(lambda im: center_crop_arr(im, args.img_size)),
        transforms.ToTensor(),
    ])
    if os.path.isdir(val_dir):
        try:
            src = datasets.ImageFolder(val_dir, transform=tf)
            source_name = 'val'
        except Exception as e:
            print(f'  note: val present but unusable ({e}); falling back to train')
    if src is None:
        src = datasets.ImageFolder(os.path.join(args.data_path, 'train'), transform=tf)
        source_name = 'train-heldout-tail'
    if len(src) < args.n_images:
        raise SystemExit(f'need {args.n_images} images, {source_name} has {len(src)}')

    rs = np.random.RandomState(args.retr_seed)
    if source_name == 'val':
        idx = rs.choice(len(src), args.n_images, replace=False)
    else:
        tail = np.arange(len(src) - 10 * args.n_images, len(src))
        idx = rs.choice(tail, args.n_images, replace=False)
    x = torch.stack([src[int(i)][0] for i in idx]).to(device)
    x = (x * 2.0 - 1.0)                                     # to [-1, 1], as training does
    # Null condition: index num_classes is the unconditional token (LabelEmbedder has
    # num_classes + 1 rows, model_jit.py:207) and is what the sampler's uncond branch uses.
    # With --conditioning real the true labels are passed instead; every arm gets the same ones,
    # and the correct match is still image identity, so same-class images remain negatives.
    if args.conditioning == 'real':
        labels_used = torch.tensor([int(src[int(i)][1]) for i in idx],
                                   dtype=torch.long, device=device)
    else:
        labels_used = torch.full((x.size(0),), args.class_num, dtype=torch.long, device=device)

    print(f'\ncheckpoint : {args.ckpt}')
    print(f'epoch      : {ckpt.get("epoch", "?")}')
    print(f'images     : {args.n_images} from {source_name}, seed {args.retr_seed}')
    print(f'blocks     : {blocks}   t grid: {tgrid}   (t=1 CLEAN, t=0 pure noise)')
    print(f'weights    : {args.weights}   centering: {args.center_mode}   '
          f'conditioning: {args.conditioning}')
    print(f'chance Recall@1 = {1.0 / args.n_images:.5f}')

    # Two independent noise draws per t: view A supplies queries, view B the candidates. Any
    # (t_q, t_k) pair then reuses them, and t_q == t_k still compares independent draws.
    torch.manual_seed(args.retr_seed)
    viewA = {t: pooled_features(model, x, t, blocks, labels_used, args.feat_batch,
                                args.center_mode) for t in tgrid}
    viewB = {t: pooled_features(model, x, t, blocks, labels_used, args.feat_batch,
                                args.center_mode) for t in tgrid}

    rows, eff = [], {}
    for b in blocks:
        eff[b] = {t: effective_rank(viewB[t][b]) for t in tgrid}
        for tq in tgrid:
            for tk in tgrid:
                sim = viewA[tq][b] @ viewB[tk][b].T           # (N, N) cosine, features normalised
                tgt = torch.arange(sim.size(0), device=sim.device)
                top5 = sim.topk(5, dim=1).indices
                r1 = float((top5[:, 0] == tgt).float().mean())
                r5 = float((top5 == tgt[:, None]).any(dim=1).float().mean())
                rows.append({'block': b, 't_q': tq, 't_k': tk, 'r1': r1, 'r5': r5})

    # Mean over ALL off-diagonal cells: the honest single-number summary. Quoting the largest
    # off-diagonal gap instead would be selecting the most favourable noise pair after the fact.
    offdiag = {}
    for b in blocks:
        v1 = [r['r1'] for r in rows if r['block'] == b and r['t_q'] != r['t_k']]
        v5 = [r['r5'] for r in rows if r['block'] == b and r['t_q'] != r['t_k']]
        offdiag[b] = (sum(v1) / len(v1), sum(v5) / len(v5))
    print('\nmean over all off-diagonal cells (t_q != t_k):')
    for b in blocks:
        print(f'  block {b:>2}:  Recall@1 {offdiag[b][0]:.4f}   Recall@5 {offdiag[b][1]:.4f}')

    for b in blocks:
        print(f'\nblock {b}  Recall@1, rows = t_q, cols = t_k')
        print('        ' + ''.join(f'{t:>8.2f}' for t in tgrid))
        for tq in tgrid:
            line = f'{tq:>7.2f} '
            for tk in tgrid:
                v = next(r['r1'] for r in rows
                         if r['block'] == b and r['t_q'] == tq and r['t_k'] == tk)
                line += f'{v:>8.4f}'
            print(line)
        print('  effective rank of the candidate views: '
              + '  '.join(f't={t:.2f}:{eff[b][t]:.1f}' for t in tgrid))

    if args.json_out:
        os.makedirs(os.path.dirname(os.path.abspath(args.json_out)) or '.', exist_ok=True)
        json.dump({
            'tag': args.tag,
            'ckpt': args.ckpt,
            'weights': args.weights,
            'center_mode': args.center_mode,
            'conditioning': args.conditioning,
            'epoch': ckpt.get('epoch', None),
            'n_images': args.n_images,
            'image_source': source_name,
            'retr_seed': args.retr_seed,
            'blocks': blocks,
            't_grid': tgrid,
            't_convention': 'z = t*x + (1-t)*eps; t=1 clean, t=0 pure noise',
            'conditioning_detail': ('null class token (index num_classes)'
                                    if args.conditioning == 'null' else 'true class labels'),
            'feature': 'backbone tokens before the projector, mean-pooled, L2-normalised',
            'eff_rank_def': '(sum lambda)^2 / sum lambda^2 of the covariance spectrum of the '
                            'L2-NORMALISED pooled features, then mean-centred. Same formula as '
                            'proj_eff_rank in denoiser.py but a DIFFERENT measurement object '
                            '(pooled backbone features here, projector output there), so the two '
                            'are not comparable in value',
            'chance_r1': 1.0 / args.n_images,
            'offdiag_mean': {str(b): {'r1': offdiag[b][0], 'r5': offdiag[b][1]} for b in blocks},
            'eff_rank': {str(b): {str(t): eff[b][t] for t in tgrid} for b in blocks},
            'rows': rows,
        }, open(args.json_out, 'w'), indent=1)
        print(f'\nwrote {args.json_out}')


if __name__ == '__main__':
    main()
