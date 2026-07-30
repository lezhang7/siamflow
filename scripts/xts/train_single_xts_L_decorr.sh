#!/bin/bash
# JiT-L/16 + XTS-Decorr (redesign 2026-05-31, rank-2). EXACT xts-asym-6to16 winner
# loss UNCHANGED + an ADDITIVE off-diagonal decorrelation term on a FIXED random
# projection of the backbone feature (raises backbone effective rank -> counters
# score over-smoothing). Bounded, cannot diverge; VICReg retained as primary
# anti-collapse. lambda_decorr warmed 0->0.05 over 5 epochs. Control = lambda_decorr 0.
set -e
set -x

source "$(dirname "${BASH_SOURCE[0]}")/../common.sh"

OUTPUT_DIR="${OUTPUT_DIR:-$OUTPUT_ROOT/JiT-L16-xts-decorr-6to16-lam0.05}"
IMAGENET_PATH="$DATA_PATH"
mkdir -p "$OUTPUT_DIR"

torchrun \
    --standalone \
    --nproc_per_node=${NPROC_PER_NODE} \
    main_jit.py \
    --model JiT-L/16 \
    --proj_dropout 0.0 \
    --P_mean -0.8 --P_std 0.8 \
    --img_size 256 --noise_scale 1.0 \
    --batch_size 128 --blr 5e-5 \
    --epochs ${EPOCHS:-600} --warmup_epochs 5 \
    --grad_clip 1.0 \
    --use_cross_timestep \
    --cross_timestep_align_layer 6 \
    --cross_timestep_align_layer_teacher 16 \
    --cross_timestep_lambda_ssl 0.5 \
    --cross_timestep_lambda_var 1.0 \
    --cross_timestep_var_gamma 1.0 \
    --cross_timestep_lambda_decorr 0.05 \
    --cross_timestep_decorr_dim 128 \
    --cross_timestep_decorr_warmup_epochs 5 \
    --gen_bsz 2048 --num_images 50000 \
    --cfg 2.4 --interval_min 0.1 --interval_max 1.0 \
    --output_dir "${OUTPUT_DIR}" --resume "${OUTPUT_DIR}" \
    --data_path "${IMAGENET_PATH}" --online_eval \
    --wandb_project "${WANDB_PROJECT}" \
    --wandb_run_name JiT-L16-xts-decorr-6to16-lam0.05
