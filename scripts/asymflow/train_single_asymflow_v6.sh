#!/bin/bash
# AsymFlow V6 — Per-patch CONTENT-ADAPTIVE projection, fixed.
#
# V5 collapsed to all-zero mask: (1) the one-sided Lagrangian had no incentive
# to keep rate > target, and (2) the same mask drove input embedding so the
# collapse destroyed input information. V6 fixes both:
#
#   FIX 1 — Standalone gate. The gate is independent of the input embedding;
#           input uses BottleneckPatchEmbed (same as baseline / V1), so any
#           gate density is safe for the network.
#
#   FIX 2 — Equality Lagrangian. The dual ascent is TWO-SIDED:
#               lambda <- clip(lambda + lr * (rate - target), -lam_max, lam_max)
#           When rate < target, lambda goes NEGATIVE, rewarding non-zero mask
#           and preventing collapse. Result: rate is driven to EXACTLY target.
#
#   FIX 3 — Sampling-time mask binarization (restores strict P^2 = P recovery).
#
# Math (JiT convention):
#   z       = t * x_0 + (1-t) * e                          (standard forward)
#   m_phi   = HardConcrete(MLP(LN(DCT(z)), t_emb))         (standalone gate)
#   v_A     = JiT(z, t, y)                                 (BottleneckPatchEmbed input)
#   v_hat   = P_phi v_A + (I-P_phi)(v_A - z)/(1-t)         (per-patch recovery)
#   loss    = ||v - v_hat||^2  +  lambda * E[|m_phi|/D]    (Equality Lagrangian)
set -e
set -x

source "$(dirname "${BASH_SOURCE[0]}")/../common.sh"

OUTPUT_DIR="${OUTPUT_DIR:-$OUTPUT_ROOT/JiT-B16-AsymFlow-V6-single}"
IMAGENET_PATH="$DATA_PATH"
mkdir -p "$OUTPUT_DIR"

torchrun \
    --standalone \
    --nproc_per_node=${NPROC_PER_NODE} \
    main_jit.py \
    --model JiT-B/16 \
    --proj_dropout 0.0 \
    --P_mean -0.8 --P_std 0.8 \
    --img_size 256 --noise_scale 1.0 \
    --batch_size 768 --blr 8.3e-6 \
    --epochs ${EPOCHS:-600} --warmup_epochs 5 \
    --grad_clip 1.0 \
    --gen_bsz 2048 --num_images 50000 \
    --cfg 2.9 --interval_min 0.1 --interval_max 1.0 \
    --use_asymflow \
    --asymflow_variant v6 \
    --asymflow_target_sparsity 0.1 \
    --asymflow_v6_gate_hidden 256 \
    --asymflow_v6_gate_mode sigmoid \
    --asymflow_v6_gate_bias_init 2.0 \
    --rate_lambda_init 0.0 \
    --rate_lambda_lr 0.01 \
    --rate_lambda_max 10.0 \
    --rate_warmup_iters 2000 \
    --output_dir "${OUTPUT_DIR}" --resume "${OUTPUT_DIR}" \
    --data_path "${IMAGENET_PATH}" --online_eval \
    --wandb_project "${WANDB_PROJECT}" \
    --wandb_run_name JiT-B16-AsymFlow-V6-perpatch-equality-sparsity0.1
