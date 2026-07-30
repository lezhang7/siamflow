#!/bin/bash
# AsymFlow V5 — Per-patch CONTENT-ADAPTIVE projection P_per_patch.
#
# Combines iter-1's hard-concrete DCT gate with the AsymFlow framework:
#   - The gate (already inside DCTPatchEmbed) produces a per-patch binary-ish
#     mask m in {0,1}^D for each patch, end-to-end learned with a Lagrangian
#     dual-ascent rate constraint targeting `target_sparsity`.
#   - This SAME mask is used as the AsymFlow projection P_per_patch in the
#     velocity recovery formula:  v_hat = P v_A + (I-P)(v_A - z)/(1-t).
#
# Math (JiT convention):
#   z      = t * x_0 + (1-t) * e                         (standard forward)
#   m_phi  = HardConcrete(MLP(LN(DCT(z)), t_emb))        (per-patch gate)
#   v_A    = JiT(z, t, y; m_phi)                         (network output)
#   v_hat  = P_phi v_A + (I-P_phi)(v_A - z)/(1-t)        (per-patch recovery)
#   loss   = ||v - v_hat||^2  +  lambda * E[|m_phi|/D]   (Lagrangian to target)
#
# Why this is novel beyond AsymFlow paper:
#   - AsymFlow uses a global static P (PCA r=8 across all patches).
#   - Information per patch is non-uniform (bg vs fg vs texture).
#   - V5 lets each patch choose its own subspace size and direction.
#   - Sparsity is constrained globally by Lagrangian dual-ascent.
#
# Hyperparams:
#   target_sparsity 0.1: average 10% of DCT coefs kept per patch (~25 dims/patch
#       out of 256 in DCT space). Background patches will go below; texture
#       patches above. AsymFlow paper r=8 = ~3% global; we're slightly more
#       generous to allow content adaptivity.
set -e
set -x

source "$(dirname "${BASH_SOURCE[0]}")/../common.sh"

OUTPUT_DIR="${OUTPUT_DIR:-$OUTPUT_ROOT/JiT-B16-AsymFlow-V5-single}"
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
    --use_dct \
    --gate_mode sigmoid \
    --gate_bias_init 2.0 \
    --target_sparsity 0.1 \
    --rate_lambda_init 0.0 \
    --rate_lambda_lr 0.01 \
    --rate_lambda_max 10.0 \
    --rate_warmup_iters 2000 \
    --dct_gate_hidden 256 \
    --use_asymflow \
    --asymflow_variant v5 \
    --asymflow_rank 256 \
    --output_dir "${OUTPUT_DIR}" --resume "${OUTPUT_DIR}" \
    --data_path "${IMAGENET_PATH}" --online_eval \
    --wandb_project "${WANDB_PROJECT}" \
    --wandb_run_name JiT-B16-AsymFlow-V5-perpatch-sparsity0.1
