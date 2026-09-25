import argparse
import datetime
import numpy as np
import os
import time
from pathlib import Path

import torch
import torch.backends.cudnn as cudnn
from torch.utils.tensorboard import SummaryWriter
import torchvision.transforms as transforms
import torchvision.datasets as datasets

from util.crop import center_crop_arr
import util.misc as misc

import copy
from engine_jit import train_one_epoch, evaluate

from denoiser import Denoiser
from util.hard_concrete import LagrangianRateController, EqualityLagrangianRateController
from util.exp_log import ExpLog
from util.linear_probe import run_linear_probe


def get_args_parser():
    parser = argparse.ArgumentParser('JiT', add_help=False)

    # architecture
    parser.add_argument('--model', default='JiT-B/16', type=str, metavar='MODEL',
                        help='Name of the model to train')
    parser.add_argument('--img_size', default=256, type=int, help='Image size')
    # --- latent-space control ---------------------------------------------------------------
    # Swaps the INPUT SPACE and nothing else, so that the paper's teacher claim (a lagged-copy
    # teacher costs FID in pixel space, and pays in latent space) can be measured as a 2x2 in
    # one codebase instead of being read across two papers. --img_size stays the IMAGE
    # resolution: it drives the crop and selects the FID statistics file, and the network's own
    # input grid is derived from it (img_size/8). Pair with --model JiT-L/2 so the token count
    # matches the pixel twin's. See util/latent_vae.py for what is and is not held fixed.
    parser.add_argument('--use_latent', action='store_true',
                        help='Train on frozen SD-VAE latents instead of pixels (control experiment)')
    parser.add_argument('--vae_path', default='stabilityai/sd-vae-ft-ema', type=str,
                        help='VAE used by --use_latent')
    parser.add_argument('--vae_chunk', default=32, type=int,
                        help='Batch chunk for the VAE decode at eval. Sampling runs at '
                             '--gen_bsz (2048) and the decoder is widest at 256 channels x '
                             '128x128, so an un-chunked call needs a single 17 GB allocation '
                             'and OOMs. Peak scales linearly in this value; decode is a '
                             'negligible share of eval wall-clock, so there is no reason to '
                             'raise it.')
    parser.add_argument('--attn_dropout', type=float, default=0.0, help='Attention dropout rate')
    parser.add_argument('--proj_dropout', type=float, default=0.0, help='Projection dropout rate')
    parser.add_argument('--grad_checkpointing', action='store_true',
                        help='Recompute transformer-block activations in the backward pass '
                             '(large activation-memory savings, ~20-30%% slower, results byte-identical). '
                             'Needed to fit large models (e.g. JiT-XL/16) at full batch.')

    # training
    parser.add_argument('--epochs', default=200, type=int)
    parser.add_argument('--warmup_epochs', type=int, default=5, metavar='N',
                        help='Epochs to warm up LR')
    parser.add_argument('--batch_size', default=128, type=int,
                        help='Batch size per GPU (effective batch size = batch_size * # GPUs)')
    parser.add_argument('--lr', type=float, default=None, metavar='LR',
                        help='Learning rate (absolute)')
    parser.add_argument('--blr', type=float, default=5e-5, metavar='LR',
                        help='Base learning rate: absolute_lr = base_lr * total_batch_size / 256')
    parser.add_argument('--min_lr', type=float, default=0., metavar='LR',
                        help='Minimum LR for cyclic schedulers that hit 0')
    parser.add_argument('--lr_schedule', type=str, default='constant',
                        help='Learning rate schedule')
    parser.add_argument('--weight_decay', type=float, default=0.0,
                        help='Weight decay (default: 0.0)')
    parser.add_argument('--grad_clip', type=float, default=0.0,
                        help='Max grad-norm. 0 disables clipping. Recommended when scaling up batch size / LR.')
    parser.add_argument('--ema_decay1', type=float, default=0.9999,
                        help='The first ema to track. Use the first ema for sampling by default.')
    parser.add_argument('--ema_decay2', type=float, default=0.9996,
                        help='The second ema to track')
    parser.add_argument('--P_mean', default=-0.8, type=float)
    parser.add_argument('--P_std', default=0.8, type=float)
    parser.add_argument('--noise_scale', default=1.0, type=float)
    parser.add_argument('--t_eps', default=5e-2, type=float)
    parser.add_argument('--label_drop_prob', default=0.1, type=float)

    # DCT adaptive tokenization (Path 1)
    parser.add_argument('--use_dct', action='store_true',
                        help='Enable DCT patchify + learned gate on coefficients')
    parser.add_argument('--gate_mode', type=str, default='sigmoid',
                        choices=['sigmoid', 'hard_concrete'],
                        help='Gate type. sigmoid (default) is smooth/robust; hard_concrete produces exact zeros but can collapse')
    parser.add_argument('--gate_bias_init', type=float, default=2.0,
                        help='Init bias for the last gate-MLP layer. Positive value keeps mask~1 at start so denoise loss can teach the gate before penalty kicks in')
    parser.add_argument('--dct_gate_hidden', type=int, default=256,
                        help='Hidden size of gate MLP inside DCTPatchEmbed')
    parser.add_argument('--target_sparsity', type=float, default=0.5,
                        help='Target fraction of DCT coefficients to keep (in [0,1])')
    parser.add_argument('--rate_lambda_init', type=float, default=0.0,
                        help='Initial Lagrangian multiplier on rate loss')
    parser.add_argument('--rate_lambda_lr', type=float, default=0.01,
                        help='Dual-ascent step size for the rate multiplier')
    parser.add_argument('--rate_lambda_max', type=float, default=10.0,
                        help='Clip the rate multiplier to this maximum')
    parser.add_argument('--rate_warmup_iters', type=int, default=2000,
                        help='Iterations at the start during which lambda stays 0, so denoise loss teaches the gate before rate penalty turns on')

    # Iter 2: frequency-progressive forward process (A+)
    parser.add_argument('--use_blurring', action='store_true',
                        help='Enable A+ iter 2: blurring forward process with learnable M_phi(t)')
    parser.add_argument('--blur_shared_channels', action='store_true', default=True,
                        help='Share frequency mask across RGB (default: True; smaller, simpler)')
    parser.add_argument('--blur_per_channel', dest='blur_shared_channels', action='store_false',
                        help='Use independent frequency mask per channel (D = C*P*P)')
    parser.add_argument('--blur_schedule_hidden', type=int, default=256,
                        help='Hidden size of FrequencyScheduleMLP')
    parser.add_argument('--blur_init_bias', type=float, default=2.0,
                        help='Init bias of last layer of schedule MLP. Positive -> M(t)~1 initially, so model sees near-complete signal at start')
    parser.add_argument('--lambda_mono', type=float, default=0.0,
                        help='Weight for monotone-in-t prior on M_phi. Default 0 (off) for vanilla iter 2')
    parser.add_argument('--lambda_smooth', type=float, default=0.0,
                        help='Weight for smoothness-in-t prior on M_phi. Default 0 (off) for vanilla iter 2')

    # AsymFlow (frequency-asymmetric variants)
    parser.add_argument('--use_asymflow', action='store_true',
                        help='Enable AsymFlow rank-asymmetric velocity prediction (frequency variant). '
                             'Network output is reinterpreted as v_A and converted to v via DCT-subspace recovery.')
    parser.add_argument('--asymflow_variant', type=str, default='v1',
                        choices=['v1', 'v2', 'v3', 'v4', 'v5', 'v6', 'v7'],
                        help='V1: static low-freq DCT subspace. V2: time-dependent cutoff. '
                             'V3: V2 + blurring forward process coupled to the same mask. '
                             'V4: V3 with strict subspace-only loss; complement is analytic. '
                             'V5: per-patch CONTENT-ADAPTIVE projection from a hard-concrete '
                             'gate (requires --use_dct). '
                             'V6: V5 fixed — standalone gate (input embed independent) + '
                             'EQUALITY Lagrangian to prevent gate collapse. '
                             'V7: BOUNDARY-VANISHING schedule: rank=min for t<=t_star, '
                             'expands to D as t->1 so (I-P) -> 0 and the 1/(1-t) blowup is '
                             'multiplied by zero.')
    parser.add_argument('--asymflow_schedule', type=str, default='linear',
                        choices=['linear', 'sqrt', 'square', 'boundary'],
                        help='Schedule for time-dependent cutoff (V2/V3/V4/V7). '
                             '"boundary" is V7-specific.')
    parser.add_argument('--asymflow_t_star', type=float, default=0.9,
                        help='V7 / boundary schedule cutoff: rank stays at min for t<=t_star, '
                             'ramps to max for t in [t_star, 1].')
    parser.add_argument('--asymflow_target_sparsity', type=float, default=0.1,
                        help='V6 only: target average mask density (=fraction of DCT coefs '
                             'kept per patch on average). Equality-constrained.')
    parser.add_argument('--asymflow_v6_gate_hidden', type=int, default=256,
                        help='V6 gate MLP hidden size')
    parser.add_argument('--asymflow_v6_gate_mode', type=str, default='sigmoid',
                        choices=['sigmoid', 'hard_concrete'],
                        help='V6 gate type; sigmoid is smooth/stable, hard_concrete is exact 0/1')
    parser.add_argument('--asymflow_v6_gate_bias_init', type=float, default=2.0,
                        help='V6 gate last-layer bias init. >0 keeps mask~1 at start.')
    parser.add_argument('--asymflow_v6_t_emb_dim', type=int, default=256,
                        help='V6 gate sinusoidal t-embedding dim')
    parser.add_argument('--asymflow_v6_binarize_sample', action='store_true', default=True,
                        help='V6: binarize gate mask at sampling (restores strict P^2=P)')
    parser.add_argument('--asymflow_v6_no_binarize_sample',
                        dest='asymflow_v6_binarize_sample', action='store_false',
                        help='V6: do NOT binarize at sampling (use soft mask)')
    parser.add_argument('--asymflow_rank', type=int, default=8,
                        help='Number of low-frequency positions per channel kept (V1). For V2/V3, '
                             'this is the max rank reached at t=1 (clean end).')
    parser.add_argument('--asymflow_min_rank', type=int, default=1,
                        help='Minimum rank kept at t=0 (noisy end). Only used by V2/V3. Must be >= 1 to avoid 0/0.')
    parser.add_argument('--asymflow_shared_channels', action='store_true', default=True,
                        help='Share frequency mask across RGB channels (default; matches blurring path)')
    parser.add_argument('--asymflow_per_channel', dest='asymflow_shared_channels',
                        action='store_false',
                        help='Use independent frequency mask per channel')

    # CFLB (Class-Free Local Builder): defer class injection to a deep frontier so
    # the early backbone is a label-unconditional local-structure builder
    # (F1/iREPA: early global semantics hurt generation; local structure drives it).
    parser.add_argument('--in_context_late', type=int, default=None,
                        help='CFLB: block index from which class (y) is injected — both the '
                             'in-context tokens AND the early adaLN-y are deferred to here. '
                             'None = baseline JiT (byte-identical). L/16 suggested: 16.')
    parser.add_argument('--cflb_keep_early_class', action='store_true',
                        help='CFLB arm-B control: defer only the in-context TOKENS to '
                             '--in_context_late but KEEP the class signal in the early adaLN. '
                             'Used to attribute any gain specifically to removing early adaLN-y.')

    # Cross-timestep self-supervised consistency (JiT × SSL, 2026-05-21 design)
    parser.add_argument('--use_cross_timestep', action='store_true',
                        help='Enable cross-timestep SSL: paired (t_s, t_t) with t_t > t_s '
                             '(teacher cleaner) and INDEPENDENT noise. Predictor + stop-grad '
                             '+ VICReg variance term provide an SSL signal that shares the '
                             'flow-matching forward — no external encoder, no augmentation, '
                             'no EMA, no contrastive negatives.')
    parser.add_argument('--cross_timestep_align_layer', type=int, default=6,
                        help='1-indexed transformer block after which features are captured '
                             'for SSL alignment (default 6 = midpoint of JiT-B/16 with depth=12)')
    parser.add_argument('--cross_timestep_lambda_ssl', type=float, default=0.5,
                        help='Weight on the cross-timestep cosine alignment loss')
    parser.add_argument('--cross_timestep_lambda_var', type=float, default=1.0,
                        help='Weight on the VICReg variance regularizer (anti-collapse)')
    parser.add_argument('--cross_timestep_var_gamma', type=float, default=1.0,
                        help='VICReg variance threshold: per-dim std is pushed >= gamma')
    parser.add_argument('--cross_timestep_proj_dim', type=int, default=0,
                        help='SSL projection output dim. 0 -> match backbone hidden_size.')
    parser.add_argument('--cross_timestep_proj_hidden', type=int, default=0,
                        help='Projector MLP hidden width. 0 -> match backbone hidden_size.')
    parser.add_argument('--cross_timestep_pred_hidden', type=int, default=0,
                        help='Predictor MLP hidden width. 0 -> match backbone hidden_size.')

    # Cross-timestep ablation flags. Defaults preserve our v0 setting.
    parser.add_argument('--cross_timestep_shared_noise', action='store_true',
                        help='[A3] Use ε_t = ε_s instead of independent noise — places teacher '
                             'and student on the same forward trajectory (SRA-style). Default off.')
    parser.add_argument('--cross_timestep_t_gap_max', type=float, default=1.0,
                        help='[A4] Cap on the (t_t - t_s) gap. 1.0 = full range (our default), '
                             '0.2 = SRA-like narrow window. t_t = t_s + U(0,1) * min(gap_max, 1-t_s).')
    parser.add_argument('--cross_timestep_align_layer_teacher', type=int, default=0,
                        help='[A2] Teacher align layer (1-indexed). 0 -> mirror student. '
                             'Use a different value to test asymmetric alignment (e.g. 8 with '
                             'student=3 reproduces SRA-style 3→8).')
    parser.add_argument('--cross_timestep_use_ema_teacher', action='store_true',
                        help='[A1] Maintain a separate EMA-tracked teacher backbone (BYOL/SRA-style). '
                             'Default off (SimSiam-style: same weights, stop-grad only).')
    parser.add_argument('--cross_timestep_ema_decay', type=float, default=0.9999,
                        help='[A1] EMA decay for the teacher backbone when --cross_timestep_use_ema_teacher. '
                             '0.9999 matches SRA. Only used if EMA teacher is enabled.')

    # MC3 + XTS-Decorr (2026-05-31 redesign workflow). Additive increments on the
    # proven winner (xts-asym, 2.25 FID). Defaults reproduce the winner exactly.
    parser.add_argument('--cross_timestep_n_teacher_views', type=int, default=1,
                        help='[MC3] Number of independent wide-gap, independent-noise teacher views '
                             'averaged (L2-normalized) in projection space. 1 = exact winner; 3 = MC3. '
                             'Lowers the alignment-target variance -> cleaner alignment gradients.')
    parser.add_argument('--cross_timestep_lambda_decorr', type=float, default=0.0,
                        help='[XTS-Decorr] Weight on the off-diagonal decorrelation of the backbone '
                             'feature via a FIXED random projection. 0 = off (winner). Raises backbone '
                             'effective rank (counters score over-smoothing); bounded, cannot diverge.')
    parser.add_argument('--cross_timestep_decorr_dim', type=int, default=128,
                        help='[XTS-Decorr] Dimensionality of the fixed random projection (Pd).')
    parser.add_argument('--cross_timestep_decorr_warmup_epochs', type=float, default=0.0,
                        help='[XTS-Decorr] Linearly warm the decorr weight 0->lambda over this many '
                             'epochs (0 = no warmup). Applies ONLY to the decorr term, not the SSL term.')

    # Path B — Multi-layer cross-timestep geometry (2026-06-18). Align SEVERAL
    # student->teacher layer pairs at once, each with its own head; per-pair losses
    # are averaged so λ keeps its single-pair scale. Empty -> single-pair winner.
    parser.add_argument('--cross_timestep_align_layers', type=str, default='',
                        help='[Path B] Comma-separated student layers, e.g. "4,6". '
                             'Non-empty enables multi-layer alignment (overrides the single '
                             '--cross_timestep_align_layer path). Requires --use_cross_timestep.')
    parser.add_argument('--cross_timestep_align_layers_teacher', type=str, default='',
                        help='[Path B] Comma-separated teacher layers paired 1:1 with the student '
                             'layers, e.g. "18,20". Empty -> mirror the student layers.')
    parser.add_argument('--cross_timestep_ml_share_head', action='store_true',
                        help='[Path B control] Route EVERY layer pair through ONE shared head '
                             'instead of one head per pair. Adds a second student depth at ZERO '
                             'extra parameters — the complement of the duplicate-pair control '
                             '("6,6"), which adds parameters at zero extra depth. Off = one head '
                             'per pair (byte-identical to before, same init-RNG consumption).')
    parser.add_argument('--cross_timestep_ml_sample_k', type=int, default=0,
                        help='[Path B] Use only this many of the K pairs per step, round-robin '
                             '(stochastic deep supervision). Gives depth COVERAGE without '
                             'inflating the total auxiliary dose and without diluting the '
                             'per-site dose. 0 = off (all pairs every step, byte-identical). '
                             'The index is a rank-invariant step counter, never torch.rand.')

    # Path C — iREPA conv-projector + spatial-norm on the SSL head (2026-06-18).
    # iREPA (ICLR 2026): spatial structure (not semantics) drives REPA. Replace the
    # per-token MLP projector with a spatial conv head and/or spatially normalize the
    # alignment target. Touches only the auxiliary head (rides the same FM forward).
    parser.add_argument('--cross_timestep_conv_proj', action='store_true',
                        help='[Path C] Use a spatial conv projector (1x1 -> GELU -> 3x3) in the '
                             'cross-timestep SSL head instead of the per-token MLP.')
    parser.add_argument('--cross_timestep_spatial_norm', action='store_true',
                        help='[Path C] Spatially normalize the SSL projection (per channel across '
                             'the N patch tokens) before alignment — emphasizes spatial structure.')
    parser.add_argument('--cross_timestep_conv_kernel', type=int, default=3,
                        help='[Path C] Kernel size of the second conv in the conv projector '
                             '(--cross_timestep_conv_proj). 1 -> pure 1x1 (no spatial mixing).')
    parser.add_argument('--cross_timestep_no_predictor', action='store_true',
                        help='[T0-3b] SimSiam ablation: drop the predictor — align the student '
                             'projection directly to the stop-grad teacher projection.')
    # Decomposition of the standardization device. Standardizing per channel across the
    # N tokens does three things at once: subtracts each channel's spatial mean,
    # rescales each channel separately, and thereby rotates the target. These modes
    # separate them so that "standardization works" can be attributed. 'full' is the
    # behaviour every published run of this project used, so the default is a no-op.
    parser.add_argument('--cross_timestep_snorm_mode', type=str, default='full',
                        choices=['full', 'scale', 'center', 'globalscale'],
                        help='What --cross_timestep_spatial_norm actually applies. full: '
                             'per-channel centre and rescale (the published behaviour). scale: '
                             'per-channel rescale only. center: per-channel centre only. '
                             'globalscale: one scalar divisor per sample, so the magnitude '
                             'changes and the per-channel geometry does not.')
    # Removes the 1/||q_s|| factor from the alignment gradient so the auxiliary term's
    # effective weight is lambda rather than lambda/||q_s||. Implemented by multiplying
    # each token's loss by its own detached ||q_s||: a cosine is degree-0 homogeneous in
    # q_s, so DIVIDING q_s by a detached scalar leaves the gradient norm unchanged and
    # only multiplying the loss cancels the factor. The second spelling is accepted
    # because launchers were written against it before the derivation was checked.
    parser.add_argument('--cross_timestep_qs_grad_unscale', '--cross_timestep_qs_detach_scale',
                        dest='cross_timestep_qs_grad_unscale', action='store_true',
                        help='Cancel the 1/||q_s|| factor in the alignment gradient, making the '
                             'auxiliary term\'s effective weight equal to its coefficient.')
    # Diagnostic only. Logs ||p_s||, ||q_s|| and the ratio of the two losses' gradient
    # norms, both taken with respect to the trunk feature where the auxiliary term
    # enters, which is the quantity the paper's effective-weight argument is about.
    parser.add_argument('--cross_timestep_log_grad_ratio', action='store_true',
                        help='Log ||p_s||, ||q_s||, and ||grad L_align|| / ||grad L_FM|| measured '
                             'at the aligned trunk feature. Costs two partial backward passes on '
                             'the steps it runs.')
    parser.add_argument('--cross_timestep_grad_log_every', type=int, default=500,
                        help='Run the --cross_timestep_log_grad_ratio probe every N optimizer '
                             'steps.')
    parser.add_argument('--probe_no_update', action='store_true',
                        help='Diagnostic pass: run the real forward and the probes but take NO '
                             'optimizer step and no EMA update, so every probed minibatch is '
                             'measured at the SAME student state. Without it a 32-minibatch probe '
                             'sweep measures 32 different states, which confounds the comparison '
                             'it is meant to make. The resulting weights are not a training '
                             'result and must not be saved over a real checkpoint.')
    parser.add_argument('--cross_timestep_probe_params', action='store_true',
                        help='Extend the grad-ratio probe from the trunk feature to the TRUNK '
                             'PARAMETERS that receive both losses, i.e. the blocks below the '
                             'alignment layer, reported per block: the norm ratio and the COSINE '
                             'between grad L_align and grad L_FM. Also, when a lagged teacher '
                             'exists, recomputes the alignment against the OTHER target source at '
                             'the same student state, same minibatch and the same teacher noise, '
                             'so online and lagged targets are compared paired rather than across '
                             'two training runs. Costs several partial backward passes on the '
                             'steps it runs; intended for a short diagnostic run, not a 600-epoch '
                             'one. Requires --cross_timestep_log_grad_ratio.')
    parser.add_argument('--cross_timestep_shuffle_tokens', action='store_true',
                        help='[Path C control] Apply a FIXED random permutation of the N spatial '
                             'tokens to BOTH student and teacher BEFORE the conv projector. The '
                             'per-token correspondence (and so the alignment loss) is preserved, '
                             'but the conv 3x3 neighborhoods become meaningless — destroys spatial '
                             'locality at unchanged conv parameter count. Proves the iREPA conv gain '
                             'comes from SPATIAL LOCALITY, not extra conv capacity.')
    parser.add_argument('--cross_timestep_var_perslot', action='store_true',
                        help='Use the PER-SLOT VICReg variance form on the token grid: std ACROSS '
                             'THE BATCH at each (token, channel), instead of the default pooled std '
                             'over all B*N tokens. The cosine alignment is saturated by any '
                             'x0-INDEPENDENT projection direction field, including one that varies '
                             'over the grid; the pooled form flattens (B, N) and cannot see that '
                             'mode, the per-slot form forces every token position to vary across '
                             'images. Default off => byte-identical to the reported runs.')
    parser.add_argument('--cross_timestep_noise_rho', type=float, default=0.0,
                        help='Correlation between the two views\' noise draws: '
                             'eps_t = rho*eps_s + sqrt(1-rho^2)*xi. The marginal law of each '
                             'view is the same for every rho, so the FM loss sees the same input '
                             'distribution and only the joint law moves. 0.0 (default) = '
                             'independent draws, byte-identical to the reported runs; 1.0 = one '
                             'shared draw, the SRA / Self-Flow endpoint (equivalently '
                             '--cross_timestep_shared_noise, which must not be combined with a '
                             'positive rho). Logged back as noise_corr.')
    parser.add_argument('--cross_timestep_pair_mode', type=str, default='cond',
                        choices=['cond', 'iid_gate', 'iid_gate_rev'],
                        help='How the student/teacher timestep PAIR is drawn. '
                             "'cond' (default, = the 2.13 arm): t_s ~ p(t) then "
                             't_t | t_s ~ U(t_s, 1) -- ordering holds on every row but the '
                             'two roles carry DIFFERENT marginals (measured E[t_s]=0.331 vs '
                             'E[t_t]=0.665), so the alignment target is drawn from a law the FM '
                             'loss never trains on. '
                             "'iid_gate': draw BOTH from p(t) independently, so each role's "
                             'marginal is EXACTLY p(t), then apply L_rep only on the rows with '
                             't_t > t_s (fires ~50%%, mean-normalized so lambda_ssl keeps its '
                             'meaning). Equal marginals and a definite ordering cannot both hold '
                             'unconditionally -- if X,Y share a marginal and Y>X a.s. then '
                             'E[Y-X]>0 while E[Y]-E[X]=0 -- so this makes the ordering exact on '
                             'exactly the rows the loss sees. The FM loss keeps all rows at '
                             't_s ~ p(t), so the generative objective is untouched. '
                             "'iid_gate_rev': gate on the OPPOSITE sign (teacher NOISIER). "
                             'Direction control for iid_gate: same marginals, same |gap| law, '
                             'same fire rate, only the sign of the information flow flips. '
                             'Single-pair path only.')
    parser.add_argument('--cross_timestep_t_t_max', type=float, default=1.0,
                        help='Upper CAP on the TEACHER timestep t_t (1.0 = no cap, byte-identical). '
                             '--cross_timestep_t_gap_max caps the GAP; this caps how clean the '
                             'teacher may get. Bayes error is monotone in cleanliness at the INPUT, '
                             'but the network\'s own features at t->1 are its least informative (the '
                             'task degenerates to copying the input), so the useful teacher timestep '
                             'is interior. Under the default schedule 16%% of draws land at t_t>0.9; '
                             '--cross_timestep_t_t_max 0.9 removes them.')

    # JEPA-Flow (2026-06-03): masked-token global-inference auxiliary ADDED on top
    # of the xts cross-timestep cosine (requires --use_cross_timestep). Brings
    # Self-Flow's intra-image masking into pixel-space JiT via a learned sentinel,
    # in feature space, with the velocity (FM) loss untouched.
    parser.add_argument('--use_jepa_flow', action='store_true',
                        help='Enable JEPA-Flow: a second masked-context forward predicts the clean '
                             'teacher features at masked positions (sentinel-input masking, deep capture, '
                             'masked-subset VICReg). Requires --use_cross_timestep. Adds 2 forwards.')
    parser.add_argument('--jepa_mask_ratio', type=float, default=0.5,
                        help='Fraction of patch tokens replaced by the learned mask sentinel (JEPA/MAE '
                             'tolerate high ratios since masked tokens are content-free).')
    parser.add_argument('--lambda_jepa', type=float, default=0.5,
                        help='Weight on the masked-only cosine prediction loss.')
    parser.add_argument('--lambda_jepa_var', type=float, default=-1.0,
                        help='Weight on the masked-subset VICReg term. <0 -> reuse cross_timestep_lambda_var.')
    parser.add_argument('--jepa_student_layer', type=int, default=12,
                        help='1-indexed block for the masked-context capture. MUST be > in_context_start '
                             '(else no global context exists at capture). B/16 in_context_start=4, L/16=8.')
    parser.add_argument('--jepa_teacher_layer', type=int, default=18,
                        help='1-indexed block for the clean-teacher capture (deep).')
    parser.add_argument('--jepa_keep_content', action='store_true',
                        help='FALSIFIER: skip the sentinel so masked positions keep their own content; '
                             'should collapse to plain xts (self-denoising). If FID == sentinel, the '
                             'sentinel (true masking) adds nothing.')

    # Global-CLS SSL (2026-06-04): cross-timestep cosine SSL on the in-context
    # (global) tokens, riding the existing FM student+teacher forwards (NO extra
    # forward -> avoids JEPA-Flow's FM-starvation). Requires --use_cross_timestep.
    parser.add_argument('--use_cls_ssl', action='store_true',
                        help='Add cross-timestep cosine SSL on the global (in-context) tokens, captured '
                             'at --cls_ssl_layer (> in_context_start), aligned student->teacher with VICReg. '
                             'Rides the FM forward (no extra forward). Requires --use_cross_timestep.')
    parser.add_argument('--cls_ssl_layer', type=int, default=12,
                        help='1-indexed block for the global-token capture. MUST be > in_context_start '
                             '(B/16=4, L/16=8).')
    parser.add_argument('--lambda_cls_ssl', type=float, default=0.5,
                        help='Weight on the global-CLS cosine alignment loss.')
    parser.add_argument('--lambda_cls_var', type=float, default=-1.0,
                        help='Weight on the global-CLS VICReg term. <0 -> reuse cross_timestep_lambda_var.')
    parser.add_argument('--cls_ssl_n_registers', type=int, default=0,
                        help='Number of DEDICATED learnable register tokens (no class content) for CLS-SSL. '
                             '0 = use the existing 32 in-context (class) tokens (which COLLAPSE the cls SSL '
                             'to copying y_emb). >0 (e.g. 8) = fresh registers that cannot copy the label, so '
                             'the cross-timestep cosine must encode image content. Recommended when --use_cls_ssl.')

    # DINO/SwAV prototype-clustering SSL (method ②, 2026-05-29). Replaces the
    # cross-timestep cosine alignment with a balanced Sinkhorn assignment to K
    # prototypes + cross-entropy — supplies the inter-sample discriminative
    # pressure that cosine alignment lacked (the diagnosed cause of the 10% ceiling).
    parser.add_argument('--use_dino', action='store_true',
                        help='Enable DINO/SwAV prototype-clustering SSL: student (noisier) '
                             'predicts the Sinkhorn-balanced prototype assignment of the '
                             'teacher (cleaner) view. Shares the FM forward; no EMA / negatives.')
    parser.add_argument('--dino_align_layer', type=int, default=6,
                        help='1-indexed block after which features are clustered (default 6).')
    parser.add_argument('--dino_lambda_ssl', type=float, default=0.5,
                        help='Weight on the SwAV cross-entropy loss.')
    parser.add_argument('--dino_n_prototypes', type=int, default=4096,
                        help='Number of cluster prototypes K.')
    parser.add_argument('--dino_proj_dim', type=int, default=0,
                        help='Prototype projection dim. 0 -> 256.')
    parser.add_argument('--dino_proj_hidden', type=int, default=0,
                        help='Projector MLP hidden width. 0 -> 2048.')
    parser.add_argument('--dino_sinkhorn_eps', type=float, default=0.05,
                        help='Sinkhorn entropic regularization (SwAV default 0.05).')
    parser.add_argument('--dino_sinkhorn_iters', type=int, default=3,
                        help='Sinkhorn-Knopp iterations (SwAV default 3).')
    parser.add_argument('--dino_student_temp', type=float, default=0.1,
                        help='Student softmax temperature (SwAV default 0.1).')

    # Representation-Conditioned Flow Matching (method ①, 2026-05-29). A global
    # bottlenecked representation r extracted from a cleaner view conditions the
    # denoising of a noisier view; FM loss flows back through r, forcing it (and
    # the align-layer features the probe reads) to be semantic. r-dropout keeps a
    # null path so sampling matches the baseline class-conditional JiT.
    parser.add_argument('--use_repcond', action='store_true',
                        help='Enable representation-conditioned flow matching: encode a global '
                             'r from a cleaner view, condition the denoiser of a noisier view on '
                             'it, train r purely via the FM loss (no λ_ssl term).')
    parser.add_argument('--repcond_align_layer', type=int, default=6,
                        help='1-indexed block whose pooled feature becomes the representation r.')
    parser.add_argument('--repcond_bottleneck_dim', type=int, default=256,
                        help='Dimensionality of r (information bottleneck; small -> semantic summary).')
    parser.add_argument('--repcond_noise_std', type=float, default=0.3,
                        help='Gaussian noise added to r during training (VIB-style capacity limit).')
    parser.add_argument('--repcond_drop_prob', type=float, default=0.5,
                        help='Probability of replacing r with the learned null (CFG-style). '
                             'The null path is what sampling uses, so generation tracks baseline.')
    parser.add_argument('--repcond_lambda_var', type=float, default=1.0,
                        help='Weight on the VICReg variance regularizer over r (anti-collapse). '
                             '0 disables it.')
    parser.add_argument('--repcond_var_gamma', type=float, default=1.0,
                        help='VICReg variance threshold on r: per-dim std pushed >= gamma.')

    # Encoder-free FID regularizers (2026-05-29). Lightweight aux terms on the
    # SINGLE standard FM forward — target FID, add no parameters, stack on baseline.
    parser.add_argument('--use_dispersive', action='store_true',
                        help='Add Dispersive Loss (Wang & He 2025): repel intermediate features '
                             'across the batch (InfoNCE w/o positives). Improves diffusion FID, '
                             'no encoder / no extra params / single forward.')
    parser.add_argument('--dispersive_lambda', type=float, default=0.5,
                        help='Weight on the dispersive loss.')
    parser.add_argument('--dispersive_tau', type=float, default=0.5,
                        help='Dispersive temperature.')
    parser.add_argument('--dispersive_metric', type=str, default='cosine',
                        choices=['cosine', 'l2', 'l2_norm'],
                        help='Pairwise similarity used by the dispersive loss (default cosine, scale-free).')
    parser.add_argument('--dispersive_layer', type=int, default=6,
                        help='1-indexed block whose pooled feature is dispersed (B/16 mid=6, L/16 mid=12).')
    parser.add_argument('--use_contrastive_fm', action='store_true',
                        help='Add Contrastive Flow Matching (ΔFM, Stoica et al. 2025): repel the '
                             'predicted velocity from another sample\'s target velocity so per-condition '
                             'flows are separable. Improves FID / fewer steps; single forward, no params.')
    parser.add_argument('--contrastive_fm_lambda', type=float, default=0.05,
                        help='Weight on the contrastive-FM negative-distance term (small; the FM '
                             'positive term anchors training).')

    # Self-Consistent Flow (SCF, 2026-05-29) — ORIGINAL FID regularizer.
    # Online trajectory self-consistency: enforce that the velocity is constant
    # along the model's OWN integral curve, evaluated at self-generated points.
    # Closes the exposure-bias gap and straightens the flow without offline reflow.
    parser.add_argument('--use_scf', action='store_true',
                        help='Enable Self-Consistent Flow: ||v_θ(z + δ·sg(v1), t+δ) - sg(v1)||^2 '
                             'added to FM. Trains on self-visited (off-manifold) points; targets FID. '
                             'Two grad forwards (~2x step). No encoder / no extra params.')
    parser.add_argument('--scf_lambda', type=float, default=0.5,
                        help='Weight on the SCF self-consistency term.')
    parser.add_argument('--scf_delta_max', type=float, default=0.2,
                        help='Max look-ahead step δ (t units). Small = local field consistency; '
                             'larger -> more aggressive online straightening (reflow-like), with '
                             'a diversity risk at the high-noise end.')

    # Pairwise Velocity Identity (PVI, 2026-05-29) — ORIGINAL FID regularizer.
    parser.add_argument('--use_pvi', action='store_true',
                        help='Enable Pairwise Velocity Identity: with shared (t, e) a pair satisfies '
                             'v_i - v_j = x_i - x_j exactly; enforce it (t-weighted) so the field stays '
                             'content-discriminative where FM regresses to the mean. Two grad forwards.')
    parser.add_argument('--pvi_lambda', type=float, default=0.25,
                        help='Weight on the PVI pairwise-identity term.')

    # Time-Marginal Moment Consistency (TMC, 2026-05-29) — ORIGINAL FID regularizer.
    parser.add_argument('--use_tmc', action='store_true',
                        help='Enable Time-Marginal Moment Consistency: align the across-batch variance '
                             'of the implied clean estimate x̂0 between a noisier and a cleaner view '
                             '(stop-grad), countering high-noise over-smoothing without forcing per-sample '
                             'equality. One grad + one no_grad forward.')
    parser.add_argument('--tmc_lambda', type=float, default=0.5,
                        help='Weight on the TMC second-moment consistency term.')

    # Path A — Self-Flow heterogeneous per-token noise (2026-06-18). A subset of patch
    # tokens is noised at a NOISIER per-token timestep on the SAME FM forward; the model
    # is told each token's noise level through PER-TOKEN adaLN conditioning and the
    # velocity target is per-token (= x - e), so no token loses its FM target (no
    # starvation). The only lever with external evidence of beating the shared-trunk
    # +0.1 ceiling (Self-Flow masking ~doubles SRA's gain). Sampling unchanged (a uniform
    # τ makes per-token adaLN identical to the scalar-t path). No new parameters.
    parser.add_argument('--use_selfflow', action='store_true',
                        help='Enable Self-Flow heterogeneous per-token noise (dual-timestep) on a '
                             'single FM forward. Alone this is Dual-Timestep Scheduling only '
                             '(Self-Flow Fig. 2b); add --selfflow_lambda_rep for the full method.')
    parser.add_argument('--selfflow_mask_ratio', type=float, default=0.5,
                        help='Fraction of patch tokens noised at the noisier per-token timestep. '
                             'Self-Flow uses R_M=0.25 for images (paper A.3); R_M<=0.5 required.')
    parser.add_argument('--selfflow_indep_t', action='store_true',
                        help='Draw the masked-token timestep independently (~training dist) instead '
                             'of forcing it strictly noisier than the base t (default: noisier). '
                             'Ignored when --selfflow_lambda_rep > 0 (the full method always draws '
                             'two independent timesteps per the paper).')
    parser.add_argument('--selfflow_lambda_rep', type=float, default=0.0,
                        help='Weight gamma on the Self-Flow representation-alignment loss L_rep '
                             '(paper Eq. 6/7; paper uses gamma=0.8). >0 switches on the FULL '
                             'Self-Flow forward: the student sees the mixed dual-timestep input and '
                             'aligns to the same network on the UNIFORMLY-noised cleaner view. '
                             'Requires --use_cross_timestep, whose align-layer / projector / teacher '
                             'flags configure the shared alignment head. 0 = Dual-Timestep only.')
    parser.add_argument('--selfflow_indep_noise', action='store_true',
                        help='Draw the teacher view its OWN noise instead of reusing the student '
                             "draw. Self-Flow Eq. 5 shares one x_1 across both views, so on the "
                             '1-R_M unmasked majority the two inputs are bit-identical and the '
                             'alignment there is satisfiable without reading image content; our '
                             'shared-vs-independent ablation measured that shortcut (2.36 vs 2.18). '
                             'Default OFF = paper-faithful. Turn ON only for the variant arm.')
    parser.add_argument('--selfflow_siam_gap', action='store_true',
                        help="Pair the two timesteps SiamFlow-style (draw t_s, then the teacher at "
                             "t_s + U*(1-t_s), capped by --cross_timestep_t_gap_max) instead of "
                             "Self-Flow's two independent draws, while keeping the dual-timestep "
                             'per-token student view. This is the "masking stacked onto SiamFlow" '
                             'arm: it isolates the view construction from the timestep pairing. '
                             'Only meaningful with --selfflow_lambda_rep > 0.')
    # Reference-faithful L_rep head. Reproduces forever208/jit_test@JiT_self_flow
    # (imagenet256_self_flow.sh), the configuration verified to train JiT+Self-Flow:
    # plain 2-layer projector, cosine loss, EMA teacher, no VICReg, no predictor,
    # layer pair from depth ratios. Mutually exclusive with --use_cross_timestep.
    parser.add_argument('--selfflow_cond_only', action='store_true',
                        help='[N1 mechanism probe] Uniform input at t_s, but STILL pass the '
                             'heterogeneous per-token tau as conditioning. Isolates the per-token '
                             'conditioning pathway. Interpretive limit: the conditioning is '
                             'deliberately inconsistent with the input, so a NULL is informative '
                             'and a loss is ambiguous. Default off.')
    parser.add_argument('--selfflow_no_token_cond', action='store_true',
                        help='[N2 mechanism probe] Heterogeneous per-token INPUT, but condition '
                             'only on the per-sample t_s (no per-token tau). Isolates the input '
                             'perturbation. Limit: the model must infer each level, so a loss can '
                             'also be task ambiguity. Default off.')
    parser.add_argument('--selfflow_homog_marginal', action='store_true',
                        help='[N3 mechanism probe] Fully HOMOGENEOUS input and conditioning, but '
                             'the per-sample timestep is drawn from the mask\'s tau marginal '
                             '(the noisier t_m with probability selfflow_mask_ratio, else t_s). '
                             'If this reproduces the masked arm, the mask has no heterogeneity '
                             'mechanism and merely reweighted the timestep schedule. Cleanest of '
                             'the three probes. Default off.')
    parser.add_argument('--selfflow_paper_head', action='store_true',
                        help='Use the reference implementation\'s L_rep head instead of our xts '
                             'head: Linear-SiLU-Linear projector on the student, EMA teacher '
                             'backbone, loss = 1 - cos, no VICReg / no predictor. Needs '
                             '--selfflow_lambda_rep > 0 and must NOT be combined with '
                             '--use_cross_timestep.')
    parser.add_argument('--selfflow_student_layer_ratio', type=float, default=0.3,
                        help='Student alignment layer as a FRACTION of depth (reference default '
                             '0.3 -> block 4 of 12 on B/16, block 7 of 24 on L/16). '
                             'Only used with --selfflow_paper_head.')
    parser.add_argument('--selfflow_teacher_layer_ratio', type=float, default=0.7,
                        help='Teacher alignment layer as a FRACTION of depth (reference default '
                             '0.7 -> block 8 of 12 on B/16, block 17 of 24 on L/16). Forced to be '
                             '> the student layer. Only used with --selfflow_paper_head.')
    parser.add_argument('--selfflow_teacher_ema_decay', type=float, default=0.9999,
                        help='EMA decay for the Self-Flow teacher backbone (paper A.3 / reference '
                             'default 0.9999). Only used with --selfflow_paper_head.')
    parser.add_argument('--selfflow_proj_hidden', type=int, default=0,
                        help='Hidden width of the Self-Flow projector; 0 = hidden_size (reference '
                             'default). Only used with --selfflow_paper_head.')

    # RET — Reference-Entropy Tilting (2026-06-19). Training-time only. The NULL
    # (label-dropped / unconditional) branch regresses to a deliberately
    # higher-entropy "broader" clean target while the CONDITIONAL branch stays
    # BYTE-IDENTICAL to baseline. Two modes (--ret_mode):
    #   'conv'  (DEFAULT) — x_tgt = x + σ·ξ, ξ a unit-std low-frequency Gaussian
    #            field; provably TEMPERS the reference (de Bruijn / EPI). Monotone.
    #   'mixup' — x_tgt = (1-λ)·x + λ·x[perm]; regime-dependent, can SHARPEN at
    #            large λ/large t (kept for the monotonicity ablation).
    # Rides the standard FM forward; ZERO extra params; sampling UNCHANGED.
    # ret_max==0 (default) is byte-identical to baseline JiT in BOTH modes.
    parser.add_argument('--use_ret', action='store_true',
                        help='Enable Reference-Entropy Tilting: regress the null branch to a '
                             'higher-entropy target (conv low-freq Gaussian field by default, '
                             'or mixup), conditional branch unchanged. Sampling unchanged.')
    parser.add_argument('--ret_mode', type=str, default='conv',
                        choices=['mixup', 'conv'],
                        help="RET broadening operator. 'conv' (default) adds a low-frequency "
                             "Gaussian field x_tgt = x + sigma*xi (tempers, monotone); 'mixup' "
                             "blends two clean images (regime-dependent, can sharpen).")
    parser.add_argument('--ret_max', type=float, default=0.0,
                        help='Broadening ceiling for the null target. conv: sigma ~ Beta(a,a)*ret_max; '
                             'mixup: lambda ~ Beta(a,a)*ret_max. 0 = byte-identical baseline. '
                             'Sweep sigma in {0.05, 0.1, 0.2}.')
    parser.add_argument('--ret_lf_band', type=float, default=0.25,
                        help='conv mode only: fraction of the lowest P*P DCT coefficients kept '
                             'when building the smooth low-frequency field xi (default 0.25).')
    parser.add_argument('--ret_beta_a', type=float, default=2.0,
                        help='Beta shape parameter a for the per-sample broadening strength ~ '
                             'Beta(a, a) (symmetric on [0,1]; a=2 -> bell-shaped, mass near 0.5).')

    # RET-S — spectrally-shaped, guidance-band-gated RET (round-11 hardening of
    # the conv mode, 2026-06-19). Two orthogonal upgrades over RET-C:
    #   (1) SPECTRAL AIM: replace RET-C's hard isotropic low-pass band (ret_lf_band)
    #       with a SMOOTH radial power-law profile M = (1 + r2/r0^2)^(-beta/2)
    #       matched to the natural-image spectrum (--ret_kernel radial). The
    #       'hardband' kernel keeps the shipped low-pass mask and is the
    #       FRONTIER-ESCAPE CONTROL arm.
    #   (2) T-GATE: confine the null-branch broadening to the cfg guidance band
    #       via a Hermite smoothstep ramp over [ret_tgate_low, +ret_tgate_delta].
    #       Launches must set --interval_min == --ret_tgate_low so the broadening
    #       coincides with where cfg actually guides.
    # ret_max==0 stays byte-identical to baseline in BOTH kernels.
    parser.add_argument('--ret_kernel', type=str, default='hardband',
                        choices=['hardband', 'radial'],
                        help="conv-mode RET field kernel. 'hardband' (default, RET-C) keeps the hard "
                             "low-pass band — the conv baseline and frontier-escape control arm; "
                             "'radial' (RET-S) uses a smooth radial power-law DCT profile matched to "
                             "the natural-image spectrum (the RET-S launcher passes this explicitly).")
    parser.add_argument('--ret_beta', type=float, default=1.0,
                        help='radial kernel: power-law exponent of the spectral profile '
                             'M = (1 + r2/r0^2)^(-beta/2). beta~1 approximates the natural-image '
                             '1/f spectrum.')
    parser.add_argument('--ret_r0', type=float, default=2.4,
                        help='radial kernel: low-radial knee r0 in DCT-index units (same units as '
                             'the sqrt of i^2+j^2 over the P*P block). Default 2.4 ~= 0.15*P for '
                             'L/16 (P=16) -> power concentrated in the lowest few radial freqs.')
    parser.add_argument('--ret_tgate_low', type=float, default=0.1,
                        help='conv-mode RET t-gate lower edge: broadening is OFF for t<low and ramps '
                             'in over [low, low+delta]. Set == --interval_min so it coincides with '
                             'the cfg guidance band. NOTE: low=0.1 does NOT exclude the t~0.3 '
                             'off-ridge band (cfg guides for t>low); excluding it needs low>~0.3 '
                             'at the cost of shrinking the guidance band. Keep SWEEPABLE.')
    parser.add_argument('--ret_tgate_delta', type=float, default=0.05,
                        help='conv-mode RET t-gate ramp width (Hermite smoothstep over '
                             '[ret_tgate_low, ret_tgate_low+delta]). 0 -> reduces to a hard step.')

    # SMP-v2 — Self-supervised Manifold Pull (2026-06-19). A tiny, gradient-ISOLATED,
    # encoder-free, teacher-free denoising autoencoder D co-trained on the SAME clean
    # ImageNet, used ONLY at sampling to add a bounded image-space "manifold pull"
    # D(x_pred_g) - x_pred_g to the guided velocity. Trunk FM training and class
    # conditioning are byte-identical to baseline; D's gradient never touches the
    # trunk (L_D depends only on x and smp_net) and the trunk's gradient never
    # touches D. --use_smp default off => baseline. --smp_beta 0 OR --use_smp off =>
    # sampling byte-identical to baseline (built-in falsifier).
    parser.add_argument('--use_smp', action='store_true',
                        help='Enable SMP-v2: co-train a gradient-isolated, encoder-free '
                             'denoising-AE data prior D and, at sampling, add a bounded '
                             'image-space pull D(x_pred_g)-x_pred_g (gated to t>tau) to the '
                             'guided velocity. Trunk + class conditioning byte-identical to baseline.')
    parser.add_argument('--smp_beta', type=float, default=0.3,
                        help='Pull strength at sampling. v_out = v_cfg + beta*gate*(D-x_pred_g). '
                             '0 => byte-identical baseline (falsifier). CAN be negative '
                             '(CONTROL SIGN / anti-pull: must WORSEN FID).')
    parser.add_argument('--smp_tau', type=float, default=0.6,
                        help='Clean-side gate threshold: the pull is active only where t>tau '
                             '(the clean side, where D was trained and x_pred_g is image-like).')
    parser.add_argument('--smp_lambda', type=float, default=1.0,
                        help='Weight of D\'s training loss L_D in the total objective '
                             '(loss_base + smp_lambda*L_D). D\'s gradient flows ONLY into smp_net.')
    parser.add_argument('--smp_gamma', type=float, default=0.5,
                        help='Clean-fixed-point anchor weight in L_D: + gamma*||D(x)-x||^2, so D '
                             'does not over-smooth real clean images.')
    parser.add_argument('--smp_width', type=int, default=64,
                        help='Base width of the small conv U-Net-lite D (down path: w, 2w, 4w).')
    parser.add_argument('--smp_corrupt_lo', type=float, default=0.6,
                        help='Lower edge of the mixing coeff a ~ U(lo, hi) so x_tilde = a*x + '
                             '(1-a)*xi matches the sampler\'s clean-side (1-t) scale.')
    parser.add_argument('--smp_corrupt_hi', type=float, default=1.0,
                        help='Upper edge of the mixing coeff a ~ U(lo, hi). hi=1.0 includes the '
                             'clean image (a=1 => x_tilde=x), reinforcing the clean fixed point.')
    parser.add_argument('--smp_random_d', action='store_true',
                        help='CONTROL RAND: random-FROZEN D (requires_grad=False, NOT trained, gets '
                             'NO gradient). SMP must beat this — the gain must come from the LEARNED prior.')
    parser.add_argument('--smp_blur', action='store_true',
                        help='CONTROL SMOOTH: replace the learned D with a fixed Gaussian blur at '
                             'sampling (no smp_net is built / trained). SMP must beat this — D must '
                             'learn structure beyond a low-pass filter.')
    parser.add_argument('--smp_blur_sigma', type=float, default=1.0,
                        help='Gaussian sigma for --smp_blur (CONTROL SMOOTH).')

    # Online linear probe (runs in-loop alongside FID eval)
    parser.add_argument('--online_probe', action='store_true',
                        help='Run ImageNet linear probe periodically during training. '
                             'Reuses the EMA-1 snapshot used for FID evaluation.')
    parser.add_argument('--probe_freq', type=int, default=200,
                        help='Linear probe every N epochs (default: 200).')
    parser.add_argument('--probe_align_layer', type=int, default=0,
                        help='Layer to probe. 0 -> use --cross_timestep_align_layer.')
    parser.add_argument('--probe_eval_t', type=float, default=1.0,
                        help='Timestep at which to extract features. 1.0 = clean.')
    parser.add_argument('--probe_feat_batch_size', type=int, default=128,
                        help='Per-GPU batch size for feature extraction.')
    parser.add_argument('--probe_classifier_epochs', type=int, default=5,
                        help='Number of linear classifier epochs (5 is enough on cached features).')
    parser.add_argument('--probe_classifier_lr', type=float, default=1e-3)
    parser.add_argument('--probe_classifier_wd', type=float, default=0.0)
    parser.add_argument('--probe_classifier_batch_size', type=int, default=4096)
    parser.add_argument('--probe_val_per_class', type=int, default=50,
                        help='If --data_path/val is missing, hold out this many images per class '
                             'from train as fallback val (default 50 → ~50K total, matches real val size).')

    parser.add_argument('--seed', default=0, type=int)
    parser.add_argument('--start_epoch', default=0, type=int, metavar='N',
                        help='Starting epoch')
    parser.add_argument('--num_workers', default=12, type=int)
    parser.add_argument('--pin_mem', action='store_true',
                        help='Pin CPU memory in DataLoader for faster GPU transfers')
    parser.add_argument('--no_pin_mem', action='store_false', dest='pin_mem')
    parser.set_defaults(pin_mem=True)

    # sampling
    parser.add_argument('--sampling_method', default='heun', type=str,
                        help='ODE samping method')
    parser.add_argument('--num_sampling_steps', default=50, type=int,
                        help='Sampling steps')
    parser.add_argument('--cfg', default=1.0, type=float,
                        help='Classifier-free guidance factor')
    parser.add_argument('--interval_min', default=0.0, type=float,
                        help='CFG interval min')
    parser.add_argument('--interval_max', default=1.0, type=float,
                        help='CFG interval max')
    parser.add_argument('--num_images', default=50000, type=int,
                        help='Number of images to generate')
    # CFG sweep (sampling-only). One process, one checkpoint load, N scored passes.
    parser.add_argument('--cfg_sweep', default='', type=str,
                        help='Comma-separated CFG points scored in ONE --evaluate_gen run. Each '
                             'point is "scale", "scale:tmin" or "scale:tmin:tmax"; omitted fields '
                             'fall back to --cfg/--interval_min/--interval_max. Every point is '
                             'sampled from the SAME re-seeded RNG state, so the points are paired '
                             '(identical initial noise per class) and differences are pure CFG. '
                             'Ignored unless --evaluate_gen is set.')
    parser.add_argument('--cfg_sweep_out', default='', type=str,
                        help='Plain-text results table for --cfg_sweep, rewritten after every '
                             'point so a partial run is still readable '
                             '(default: {output_dir}/cfg_sweep_results.txt).')
    parser.add_argument('--cfg_sweep_note', default='', type=str,
                        help="Free text printed in the --cfg_sweep_out header, '|' = newline. "
                             'Use it to say what each group of points is for.')
    parser.add_argument('--eval_freq', type=int, default=40,
                        help='Frequency (in epochs) for evaluation')
    parser.add_argument('--online_eval', action='store_true')
    parser.add_argument('--evaluate_gen', action='store_true')
    parser.add_argument('--gen_bsz', type=int, default=256,
                        help='Generation batch size')
    # Quality evaluation beyond FID/IS. Both default to off, so every existing run is unaffected.
    parser.add_argument('--eval_prc_ref', default='', type=str,
                        help='Directory of REAL images to score precision/recall against. '
                             'Precision/recall needs the reference set\'s features, which the '
                             'mu/sigma in fid_stats/ cannot supply, so a folder is required; build '
                             'one with prepare_ref.py --max_images 50000 --stratify. When set, FID '
                             'is computed against this folder rather than the npz, so the FID it '
                             'reports is not necessarily identical to the npz-based one.')
    parser.add_argument('--eval_sample_classes', default='', type=str,
                        help='Comma-separated class ids to keep generated images for, as a '
                             'fixed-rule sample sheet. Declare them BEFORE the run: image index '
                             'maps to class deterministically, so nothing here depends on looking '
                             'at the outputs first.')
    parser.add_argument('--eval_sample_per_class', default=4, type=int,
                        help='Images kept per class in --eval_sample_classes.')

    # dataset
    parser.add_argument('--data_path', default='./data/imagenet', type=str,
                        help='Path to the dataset')
    parser.add_argument('--class_num', default=1000, type=int)

    # checkpointing
    parser.add_argument('--output_dir', default='./output_dir',
                        help='Directory to save outputs (empty for no saving)')
    parser.add_argument('--resume', default='',
                        help='Folder that contains checkpoint to resume from')
    parser.add_argument('--save_last_freq', type=int, default=5,
                        help='Frequency (in epochs) to save checkpoints')
    parser.add_argument('--log_freq', default=100, type=int)
    parser.add_argument('--device', default='cuda',
                        help='Device to use for training/testing')

    # wandb
    parser.add_argument('--wandb_project', default='', type=str,
                        help='WandB project name; leave empty to disable wandb logging')
    parser.add_argument('--wandb_run_name', default='', type=str,
                        help='WandB run name; leave empty to auto-derive from output_dir')
    parser.add_argument('--wandb_mode', default='online', choices=['online', 'offline', 'disabled'])

    # distributed training
    parser.add_argument('--world_size', default=1, type=int,
                        help='Number of distributed processes')
    parser.add_argument('--local_rank', default=-1, type=int)
    parser.add_argument('--dist_on_itp', action='store_true')
    parser.add_argument('--dist_url', default='env://',
                        help='URL used to set up distributed training')

    return parser


def parse_cfg_sweep(spec, args):
    """Parse --cfg_sweep into an ordered list of (scale, tmin, tmax) points.

    Accepted per-point forms: "scale", "scale:tmin", "scale:tmin:tmax". Omitted
    fields fall back to --cfg / --interval_min / --interval_max, so "1.0" means
    "no guidance at the default interval" and "3.0:0.2" means "scale 3.0, CFG
    active on t in (0.2, interval_max)".
    """
    points = []
    for raw in spec.split(','):
        raw = raw.strip()
        if not raw:
            continue
        fields = raw.split(':')
        assert len(fields) <= 3, f"Bad --cfg_sweep point '{raw}': expected scale[:tmin[:tmax]]"
        scale = float(fields[0])
        tmin = float(fields[1]) if len(fields) > 1 and fields[1] != '' else args.interval_min
        tmax = float(fields[2]) if len(fields) > 2 and fields[2] != '' else args.interval_max
        assert 0.0 <= tmin < tmax <= 1.0, (
            f"Bad --cfg_sweep point '{raw}': need 0 <= tmin < tmax <= 1, got ({tmin}, {tmax})")
        point = (scale, tmin, tmax)
        assert point not in points, (
            f"Duplicate --cfg_sweep point {point}: evaluate() names its image folder by "
            f"(cfg, interval), so duplicates would collide on disk.")
        points.append(point)
    assert points, "--cfg_sweep was set but parsed to zero points"
    return points


def write_cfg_sweep_table(path, points, results, args, header_lines=()):
    """Rewrite the whole results txt from scratch (rank-0 only).

    Called after every point, so the file is complete-as-of-now at all times and a
    preempted or still-running sweep is readable. `results` maps a point index to
    (fid, inception_score, seconds); missing indices print as PENDING.
    """
    done = [(p, results[i]) for i, p in enumerate(points) if i in results]
    best = min(done, key=lambda r: r[1][0]) if done else None

    lines = []
    lines.append('=' * 78)
    lines.append('CFG SWEEP — FID / Inception Score')
    lines.append('=' * 78)
    lines.extend(header_lines)
    lines.append(f'sampler            : {args.sampling_method}, {args.num_sampling_steps} steps')
    lines.append(f'images per point   : {args.num_images}  (resolution {args.img_size})')
    lines.append(f'seed               : {args.seed} (re-seeded identically before every point → paired)')
    lines.append(f'points done        : {len(done)}/{len(points)}')
    lines.append('')
    if best is not None:
        b_point, (b_fid, b_is, _) = best
        lines.append(f'BEST SO FAR        : FID {b_fid:.4f}   IS {b_is:.2f}   '
                     f'at cfg {b_point[0]:g}, t in ({b_point[1]:g}, {b_point[2]:g})')
        lines.append('')

    # Table 1: sorted by cfg scale, then by interval — the curve to read.
    lines.append('-' * 78)
    lines.append('  cfg scale   cfg interval        FID        IS      minutes')
    lines.append('-' * 78)
    for point in sorted(points, key=lambda p: (p[0], p[1], p[2])):
        i = points.index(point)
        scale, tmin, tmax = point
        label = 'off (cfg=1)' if scale == 1.0 else f'({tmin:g}, {tmax:g})'
        if i in results:
            fid, isc, secs = results[i]
            mark = '  <-- best' if best is not None and point == best[0] else ''
            lines.append(f'  {scale:9.2f}   {label:<16s} {fid:9.4f} {isc:9.2f} {secs / 60:11.1f}{mark}')
        else:
            lines.append(f'  {scale:9.2f}   {label:<16s} {"PENDING":>9s} {"-":>9s} {"-":>11s}')
    lines.append('-' * 78)
    lines.append('')

    # Table 2: completion order — tells you what the sweep did, in the order it did it.
    lines.append('completion order (front-loaded so a partial run already sketches the curve):')
    for i, point in enumerate(points):
        scale, tmin, tmax = point
        status = (f'FID {results[i][0]:.4f}  IS {results[i][1]:.2f}'
                  if i in results else 'pending')
        lines.append(f'  {i + 1:2d}. cfg {scale:<5g} t in ({tmin:g}, {tmax:g})   {status}')
    lines.append('=' * 78)
    # Sentinel: the whole table is echoed to stdout after every point, so tooling can
    # recover the latest copy from the task log if the artifact volume has not synced.
    lines.append('end of table')

    with open(path, 'w') as f:
        f.write('\n'.join(lines) + '\n')
        f.flush()
        os.fsync(f.fileno())
    return '\n'.join(lines)


def main(args):
    misc.init_distributed_mode(args)
    print('Job directory:', os.path.dirname(os.path.realpath(__file__)))
    print("Arguments:\n{}".format(args).replace(', ', ',\n'))

    # The gradient-ratio probe takes torch.autograd.grad twice with retain_graph=True on a graph
    # that torch.compile has already built a backward for. With donated buffers on, that raises
    # "This backward function was compiled with non-empty donated buffers which requires
    # create_graph=False and retain_graph=False", the probe disables itself after one step, and the
    # run burns its budget logging a single stale sample. Turning donated buffers off costs some
    # activation memory and is scoped to runs that ask for the probe, so no other configuration
    # changes. Must happen before the first compile.
    if getattr(args, 'cross_timestep_log_grad_ratio', False):
        import torch._functorch.config as _ft_config
        _ft_config.donated_buffer = False
        print('[xts grad probe] torch._functorch.config.donated_buffer = False '
              '(required for retain_graph=True on a compiled backward)')

    # Latent-control guards. Every one of these is a silent-wrong-result path, which is the
    # failure class that has cost this project the most (a training-only conditioning pathway
    # that never reached the sampler cost four 600-epoch runs). Fail before step 1.
    if getattr(args, 'use_latent', False):
        assert args.model.endswith('/2'), (
            f"--use_latent with --model {args.model}: at img_size {args.img_size} the latent grid "
            f"is {args.img_size // 8}x{args.img_size // 8}, so only a patch-2 model gives the 256 "
            f"tokens the pixel twin has. Use --model JiT-L/2.")
        for _f in ('use_dct', 'use_blurring', 'use_asymflow'):
            assert not getattr(args, _f, False), (
                f"--{_f} operates on pixel patches (DCT bases, Gaussian blur, frequency masks) "
                f"and is meaningless on VAE latents; it would run without erroring.")
        assert not getattr(args, 'online_probe', False), (
            "--online_probe feeds raw images to the network, which now expects latents.")
        try:
            from util import latent_vae  # noqa: F401
            latent_vae.get_vae(args.vae_path, device='cpu')
        except Exception as _e:
            raise SystemExit(
                f"--use_latent could not load the VAE ({args.vae_path}): {_e}\n"
                f"It needs `pip install diffusers`; the weights download from HuggingFace on first use.")
        print(f"LATENT CONTROL: {args.img_size}px -> {args.img_size // 8}^2 x 4 latents, "
              f"model {args.model}, FID still scored on decoded 256px images.")


    # only INSIDE `if use_cross_timestep:` in the Denoiser, so passing it alone silently
    # trains a plain baseline under a run name that claims multi-layer alignment. Same
    # for the two multi-layer-only modifiers. Fail before the first step, not after a
    # 600-epoch run.
    if not getattr(args, 'use_cross_timestep', False):
        for _f in ('cross_timestep_align_layers', 'cross_timestep_align_layers_teacher'):
            assert not (getattr(args, _f, '') or '').strip(), (
                f"--{_f} requires --use_cross_timestep (it is ignored otherwise, "
                f"which would silently train a plain baseline).")
        assert not getattr(args, 'cross_timestep_ml_share_head', False), (
            "--cross_timestep_ml_share_head requires --use_cross_timestep "
            "--cross_timestep_align_layers.")
        assert getattr(args, 'cross_timestep_ml_sample_k', 0) == 0, (
            "--cross_timestep_ml_sample_k requires --use_cross_timestep "
            "--cross_timestep_align_layers.")
    else:
        _ml = (getattr(args, 'cross_timestep_align_layers', '') or '').strip()
        if not _ml:
            assert not getattr(args, 'cross_timestep_ml_share_head', False), (
                "--cross_timestep_ml_share_head only applies to the multi-layer path; "
                "pass --cross_timestep_align_layers.")
            assert getattr(args, 'cross_timestep_ml_sample_k', 0) == 0, (
                "--cross_timestep_ml_sample_k only applies to the multi-layer path; "
                "pass --cross_timestep_align_layers.")

    device = torch.device(args.device)

    # Set seeds for reproducibility
    seed = args.seed + misc.get_rank()
    torch.manual_seed(seed)
    np.random.seed(seed)

    cudnn.benchmark = True

    num_tasks = misc.get_world_size()
    global_rank = misc.get_rank()

    # Set up TensorBoard logging (only on main process)
    if global_rank == 0 and args.output_dir is not None:
        os.makedirs(args.output_dir, exist_ok=True)
        log_writer = SummaryWriter(log_dir=args.output_dir)
    else:
        log_writer = None

    # Set up JSONL diagnostic logger (rank-0 only). Captures all signals needed
    # to diagnose AsymFlow / blurring convergence offline. File: {output_dir}/exp_log.jsonl
    exp_log = ExpLog(args.output_dir, args=args) if global_rank == 0 else None

    # Set up WandB (rank-0 only). Uses a stable run-id file under output_dir to allow resume.
    wandb_run = None
    if global_rank == 0 and args.wandb_project:
        try:
            import wandb
            run_id_path = os.path.join(args.output_dir, 'wandb_run_id.txt')
            if os.path.exists(run_id_path):
                with open(run_id_path) as f:
                    run_id = f.read().strip()
                resume_mode = 'allow'
            else:
                run_id = wandb.util.generate_id()
                with open(run_id_path, 'w') as f:
                    f.write(run_id)
                resume_mode = 'never'

            run_name = args.wandb_run_name or os.path.basename(os.path.normpath(args.output_dir))
            wandb_run = wandb.init(
                project=args.wandb_project,
                name=run_name,
                id=run_id,
                resume=resume_mode,
                mode=args.wandb_mode,
                config=vars(args),
                dir=args.output_dir,
            )
            print(f"WandB initialized: project={args.wandb_project} name={run_name} id={run_id}")
        except Exception as e:
            print(f"WandB init failed ({e}); continuing without wandb")
            wandb_run = None

    # Data augmentation transforms
    transform_train = transforms.Compose([
        transforms.Lambda(lambda img: center_crop_arr(img, args.img_size)),
        transforms.RandomHorizontalFlip(),
        transforms.PILToTensor()
    ])

    dataset_train = datasets.ImageFolder(os.path.join(args.data_path, 'train'), transform=transform_train)
    print(dataset_train)

    sampler_train = torch.utils.data.DistributedSampler(
        dataset_train, num_replicas=num_tasks, rank=global_rank, shuffle=True
    )
    print("Sampler_train =", sampler_train)

    data_loader_train = torch.utils.data.DataLoader(
        dataset_train, sampler=sampler_train,
        batch_size=args.batch_size,
        num_workers=args.num_workers,
        pin_memory=args.pin_mem,
        drop_last=True
    )

    # Probe loaders (deterministic, no augmentation). Built once and reused
    # across periodic probe calls; cheap to keep alive (lazy iteration).
    probe_train_loader = None
    probe_val_loader = None
    if args.online_probe:
        from collections import defaultdict
        probe_transform = transforms.Compose([
            transforms.Lambda(lambda img: center_crop_arr(img, args.img_size)),
            transforms.PILToTensor(),
        ])
        probe_train_full = datasets.ImageFolder(
            os.path.join(args.data_path, 'train'), transform=probe_transform)
        val_path = os.path.join(args.data_path, 'val')
        # Count actual JPEGs — an empty val/ skeleton from a failed prep would
        # still pass `isdir`, but ImageFolder would crash with "no valid file"
        # because the wnid subdirs are empty. Treat <40K files as "no val".
        n_val_files = 0
        if os.path.isdir(val_path):
            for sub in os.listdir(val_path):
                sub_dir = os.path.join(val_path, sub)
                if os.path.isdir(sub_dir):
                    n_val_files += sum(1 for _ in os.scandir(sub_dir))
                    if n_val_files >= 40000:
                        break
        if n_val_files >= 40000:
            probe_train_set = probe_train_full
            probe_val_set = datasets.ImageFolder(val_path, transform=probe_transform)
            print(f"[probe] using val folder {val_path} ({n_val_files}+ images)")
        else:
            # No real val (or only empty skeleton from a failed prep) — fall back
            # to a deterministic train held-out.
            if n_val_files > 0:
                print(f"[probe] val folder exists but only has {n_val_files} files "
                      f"(< 40K); falling back to train held-out")
            per_class_val = args.probe_val_per_class
            class_to_idx = defaultdict(list)
            for i, (_p, c) in enumerate(probe_train_full.samples):
                class_to_idx[c].append(i)
            val_idx, train_idx = [], []
            for c, idxs in class_to_idx.items():
                val_idx.extend(idxs[-per_class_val:])
                train_idx.extend(idxs[:-per_class_val])
            probe_train_set = torch.utils.data.Subset(probe_train_full, train_idx)
            probe_val_set = torch.utils.data.Subset(probe_train_full, val_idx)
            print(f"[probe] no val folder at {val_path}; held out last "
                  f"{per_class_val}/class from train -> "
                  f"{len(probe_val_set)} val / {len(probe_train_set)} train")
        probe_train_sampler = torch.utils.data.DistributedSampler(
            probe_train_set, num_replicas=num_tasks, rank=global_rank, shuffle=False)
        probe_val_sampler = torch.utils.data.DistributedSampler(
            probe_val_set, num_replicas=num_tasks, rank=global_rank, shuffle=False)
        probe_train_loader = torch.utils.data.DataLoader(
            probe_train_set, sampler=probe_train_sampler,
            batch_size=args.probe_feat_batch_size,
            num_workers=args.num_workers, pin_memory=True, drop_last=False)
        probe_val_loader = torch.utils.data.DataLoader(
            probe_val_set, sampler=probe_val_sampler,
            batch_size=args.probe_feat_batch_size,
            num_workers=args.num_workers, pin_memory=True, drop_last=False)
        print(f"Online probe enabled: every {args.probe_freq} epochs")

    torch._dynamo.config.cache_size_limit = 128
    torch._dynamo.config.optimize_ddp = False

    # Create denoiser
    model = Denoiser(args)

    print("Model =", model)
    n_params = sum(p.numel() for p in model.parameters() if p.requires_grad)
    print("Number of trainable parameters: {:.6f}M".format(n_params / 1e6))

    # Echo the resolved Self-Flow geometry. The layer pair is derived from depth RATIOS,
    # so the actual block indices are worth having in the log rather than recomputing.
    if getattr(args, 'use_selfflow', False):
        if getattr(args, 'selfflow_paper_head', False):
            print("Self-Flow (reference head): R_M={}, gamma={}, student_layer={}, "
                  "teacher_layer={}, teacher_ema={}".format(
                      args.selfflow_mask_ratio, args.selfflow_lambda_rep,
                      model.selfflow_student_layer, model.selfflow_teacher_layer,
                      args.selfflow_teacher_ema_decay))
        elif args.selfflow_lambda_rep > 0:
            print("Self-Flow (xts head): R_M={}, gamma={}, student_layer={}, "
                  "teacher_layer={}, ema_teacher={}".format(
                      args.selfflow_mask_ratio, args.selfflow_lambda_rep,
                      args.cross_timestep_align_layer,
                      args.cross_timestep_align_layer_teacher,
                      args.cross_timestep_use_ema_teacher))
        else:
            print("Self-Flow (dual-timestep only): R_M={}, indep_t={}".format(
                args.selfflow_mask_ratio, args.selfflow_indep_t))

    model.to(device)

    eff_batch_size = args.batch_size * misc.get_world_size()
    if args.lr is None:  # only base_lr (blr) is specified
        args.lr = args.blr * eff_batch_size / 256

    print("Base lr: {:.2e}".format(args.lr * 256 / eff_batch_size))
    print("Actual lr: {:.2e}".format(args.lr))
    print("Effective batch size: %d" % eff_batch_size)

    model = torch.nn.parallel.DistributedDataParallel(
        model, device_ids=[args.gpu],
        find_unused_parameters=(
            getattr(args, 'use_cross_timestep', False)
            or getattr(args, 'use_dino', False)
            or getattr(args, 'use_repcond', False)
        ),
    )
    model_without_ddp = model.module

    # Set up optimizer with weight decay adjustment for bias and norm layers
    param_groups = misc.add_weight_decay(model_without_ddp, args.weight_decay)
    optimizer = torch.optim.AdamW(param_groups, lr=args.lr, betas=(0.9, 0.95))
    print(optimizer)

    # Resume from checkpoint if provided
    checkpoint_path = os.path.join(args.resume, "checkpoint-last.pth") if args.resume else None
    if checkpoint_path and os.path.exists(checkpoint_path):
        checkpoint = torch.load(checkpoint_path, map_location='cpu', weights_only=False)
        # [P2] Resume is strict AND by directory, and any two arms with the same head
        # count have IDENTICAL state-dict shapes — so a stale checkpoint-last.pth left in
        # a reused output dir loads without error under a DIFFERENT alignment geometry,
        # producing a run that is a silent blend of two configs. Refuse instead.
        _saved_args = checkpoint.get('args', None)
        if _saved_args is not None:
            _guard = (
                'model', 'seed', 'use_cross_timestep',
                'cross_timestep_align_layer', 'cross_timestep_align_layer_teacher',
                'cross_timestep_align_layers', 'cross_timestep_align_layers_teacher',
                'cross_timestep_lambda_ssl', 'cross_timestep_lambda_var',
                'cross_timestep_var_gamma', 'cross_timestep_conv_proj',
                'cross_timestep_spatial_norm', 'cross_timestep_ml_share_head',
                'cross_timestep_ml_sample_k',
                # These four also change the alignment objective while leaving every
                # state-dict key and shape identical — i.e. exactly the silent class this
                # guard exists to catch.
                'cross_timestep_snorm_mode', 'cross_timestep_qs_grad_unscale',
                'cross_timestep_no_predictor', 'cross_timestep_shared_noise',
                'cross_timestep_t_gap_max', 'cross_timestep_use_ema_teacher',
                'cross_timestep_n_teacher_views', 'cross_timestep_var_perslot',
                'cross_timestep_t_t_max',
                'cross_timestep_pair_mode', 'cross_timestep_noise_rho',
                # Self-Flow: same story — these change the objective/view construction
                # while leaving every state-dict key and shape identical. Checkpoints
                # written before the 2026-08-04 per-token-adaLN fix are ALSO shape-
                # identical and cannot be detected here, so start fixed Self-Flow runs
                # in a FRESH --output_dir rather than resuming a pre-fix directory.
                'use_selfflow', 'selfflow_mask_ratio', 'selfflow_lambda_rep',
                'selfflow_indep_t', 'selfflow_indep_noise', 'selfflow_siam_gap',
                'selfflow_cond_only', 'selfflow_no_token_cond', 'selfflow_homog_marginal',
                'selfflow_paper_head', 'selfflow_student_layer_ratio',
                'selfflow_teacher_layer_ratio', 'selfflow_teacher_ema_decay',
                'selfflow_proj_hidden',
            )
            _bad = [(f, getattr(_saved_args, f), getattr(args, f))
                    for f in _guard
                    if hasattr(_saved_args, f) and hasattr(args, f)
                    and getattr(_saved_args, f) != getattr(args, f)]
            assert not _bad, (
                f"Refusing to resume {checkpoint_path}: it was written by a DIFFERENT "
                f"configuration. Mismatches (field, checkpoint, now): {_bad}. "
                f"Use a fresh --output_dir/--resume directory for this arm.")
        model_without_ddp.load_state_dict(checkpoint['model'])

        ema_state_dict1 = checkpoint['model_ema1']
        ema_state_dict2 = checkpoint['model_ema2']
        model_without_ddp.ema_params1 = [ema_state_dict1[name].cuda() for name, _ in model_without_ddp.named_parameters()]
        model_without_ddp.ema_params2 = [ema_state_dict2[name].cuda() for name, _ in model_without_ddp.named_parameters()]
        print("Resumed checkpoint from", args.resume)

        if 'optimizer' in checkpoint and 'epoch' in checkpoint:
            optimizer.load_state_dict(checkpoint['optimizer'])
            args.start_epoch = checkpoint['epoch'] + 1
            print("Loaded optimizer & scaler state!")
        saved_rate_state = checkpoint.get('rate_controller', None)
        del checkpoint
    else:
        model_without_ddp.ema_params1 = copy.deepcopy(list(model_without_ddp.parameters()))
        model_without_ddp.ema_params2 = copy.deepcopy(list(model_without_ddp.parameters()))
        print("Training from scratch")
        saved_rate_state = None

    # Lagrangian dual controller for DCT rate (keeps running lambda across epochs)
    if args.use_dct:
        rate_controller = LagrangianRateController(
            target=args.target_sparsity,
            lam_init=args.rate_lambda_init,
            lam_lr=args.rate_lambda_lr,
            lam_max=args.rate_lambda_max,
            warmup_iters=args.rate_warmup_iters,
        )
        if saved_rate_state is not None:
            rate_controller.load_state_dict(saved_rate_state)
            print("Resumed rate_controller state:", rate_controller.state_dict())
    elif getattr(args, 'use_asymflow', False) and getattr(args, 'asymflow_variant', 'v1') == 'v6':
        # V6: equality-constrained (two-sided) Lagrangian on the standalone gate's rate.
        # lam can go negative, pushing the gate UP when rate < target (prevents collapse).
        rate_controller = EqualityLagrangianRateController(
            target=args.asymflow_target_sparsity,
            lam_init=args.rate_lambda_init,
            lam_lr=args.rate_lambda_lr,
            lam_max=args.rate_lambda_max,
            warmup_iters=args.rate_warmup_iters,
        )
        if saved_rate_state is not None:
            rate_controller.load_state_dict(saved_rate_state)
            print("Resumed V6 EqualityLagrangianRateController state:", rate_controller.state_dict())
    else:
        rate_controller = None

    # Evaluate generation
    if args.evaluate_gen:
        print("Evaluating checkpoint at {} epoch".format(args.start_epoch))

        # CFG sweep: score N (scale, interval) points from ONE checkpoint load. The
        # RNG is re-seeded to the SAME state before every point, so all points share
        # the initial noise per class and the FID differences are pure CFG.
        if args.cfg_sweep:
            points = parse_cfg_sweep(args.cfg_sweep, args)
            out_txt = args.cfg_sweep_out or os.path.join(args.output_dir, 'cfg_sweep_results.txt')
            header = [
                f'checkpoint         : {checkpoint_path}',
                f'model              : {args.model}   (epoch in ckpt: {args.start_epoch - 1})',
            ]
            if args.cfg_sweep_note:
                header.append('')
                header.extend(args.cfg_sweep_note.split('|'))
                header.append('')
            print(f"CFG sweep: {len(points)} points -> {out_txt}")
            results = {}
            if misc.is_main_process():
                write_cfg_sweep_table(out_txt, points, results, args, header)
            for i, (scale, tmin, tmax) in enumerate(points):
                model_without_ddp.cfg_scale = scale
                model_without_ddp.cfg_interval = (tmin, tmax)
                print(f"[cfg sweep {i + 1}/{len(points)}] cfg={scale:g} interval=({tmin:g}, {tmax:g})")
                t0 = time.time()
                torch.cuda.empty_cache()
                with torch.random.fork_rng():
                    torch.manual_seed(seed)
                    with torch.no_grad():
                        fid, isc = evaluate(model_without_ddp, args, 0, batch_size=args.gen_bsz,
                                            log_writer=log_writer, wandb_run=wandb_run,
                                            exp_log=exp_log,
                                            metric_tag=f'_cfg{scale:g}_int{tmin:g}_res{args.img_size}')
                torch.cuda.empty_cache()
                if misc.is_main_process():
                    results[i] = (fid, isc, time.time() - t0)
                    table = write_cfg_sweep_table(out_txt, points, results, args, header)
                    print(table)
            return

        with torch.random.fork_rng():
            torch.manual_seed(seed)
            with torch.no_grad():
                evaluate(model_without_ddp, args, 0, batch_size=args.gen_bsz,
                         log_writer=log_writer, wandb_run=wandb_run, exp_log=exp_log)
        return

    # Training loop
    print(f"Start training for {args.epochs} epochs")
    start_time = time.time()
    for epoch in range(args.start_epoch, args.epochs):
        if args.distributed:
            data_loader_train.sampler.set_epoch(epoch)

        train_one_epoch(model, model_without_ddp, data_loader_train, optimizer, device, epoch,
                        log_writer=log_writer, args=args, rate_controller=rate_controller,
                        wandb_run=wandb_run, exp_log=exp_log)

        # Save checkpoint periodically
        if epoch % args.save_last_freq == 0 or epoch + 1 == args.epochs:
            misc.save_model(
                args=args,
                model_without_ddp=model_without_ddp,
                optimizer=optimizer,
                epoch=epoch,
                epoch_name="last",
                rate_controller=rate_controller,
            )

        if epoch % 100 == 0 and epoch > 0:
            misc.save_model(
                args=args,
                model_without_ddp=model_without_ddp,
                optimizer=optimizer,
                epoch=epoch,
                rate_controller=rate_controller,
            )

        # Perform online evaluation at specified intervals
        if args.online_eval and (epoch % args.eval_freq == 0 or epoch + 1 == args.epochs):
            torch.cuda.empty_cache()
            with torch.no_grad():
                evaluate(model_without_ddp, args, epoch, batch_size=args.gen_bsz,
                         log_writer=log_writer, wandb_run=wandb_run, exp_log=exp_log)
            torch.cuda.empty_cache()

        # Periodic linear probe (every --probe_freq epochs, plus the final epoch).
        # Skipped at epoch 0 (probing random init wastes compute).
        if args.online_probe and epoch > 0 and (
                epoch % args.probe_freq == 0 or epoch + 1 == args.epochs):
            torch.cuda.empty_cache()
            run_linear_probe(model_without_ddp, probe_train_loader, probe_val_loader, args,
                             epoch, device, log_writer=log_writer,
                             wandb_run=wandb_run, exp_log=exp_log)
            torch.cuda.empty_cache()

        if misc.is_main_process() and log_writer is not None:
            log_writer.flush()

    total_time = time.time() - start_time
    total_time_str = str(datetime.timedelta(seconds=int(total_time)))
    print('Training time:', total_time_str)


if __name__ == '__main__':
    args = get_args_parser().parse_args()
    Path(args.output_dir).mkdir(parents=True, exist_ok=True)
    main(args)
