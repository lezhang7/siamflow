#!/bin/bash
# AsymFlow V4 — True coupled-with-blurring AsymFlow with subspace-only loss.
#
# Math (JiT convention):
#   forward: z = t * P_t(x_0) + (1-t) * e          (same as V3)
#   target:  v = P_t(x_0) - e
#   loss:    || P_t * (v - v_A_pred) ||^2          (subspace only!)
#   recovery (sampling):
#       v_hat = P_t v_A - Q_t z / (1-t)            (closed-form complement)
#
# Why V4 is structurally beyond rank-AsymFlow:
#   Q_t v = -Q_t e = -Q_t z / (1-t)   <-- closed-form, no learning needed
#   Network capacity entirely focused on P_t-subspace prediction.
#   The rank view CANNOT exploit this because there's no shared basis between
#   its (static) P and the forward process.
#
# Hyperparams identical to V2/V3 for direct comparison.
set -e
set -x

source "$(dirname "${BASH_SOURCE[0]}")/../common.sh"

OUTPUT_DIR="${OUTPUT_DIR:-$OUTPUT_ROOT/JiT-B16-AsymFlow-V4-single}"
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
    --asymflow_variant v4 \
    --asymflow_rank 256 \
    --asymflow_min_rank 4 \
    --asymflow_schedule linear \
    --asymflow_shared_channels \
    --output_dir "${OUTPUT_DIR}" --resume "${OUTPUT_DIR}" \
    --data_path "${IMAGENET_PATH}" --online_eval \
    --wandb_project "${WANDB_PROJECT}" \
    --wandb_run_name JiT-B16-AsymFlow-V4-coupled-strict-linear-min4
