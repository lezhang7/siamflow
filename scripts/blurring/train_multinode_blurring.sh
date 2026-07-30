#!/bin/bash
# Iter 2 (A+) · JiT-B/16 + Blurring forward process with learnable M_phi(t).
# Multi-node launcher.
set -e
set -x

source "$(dirname "${BASH_SOURCE[0]}")/../common.sh"

OUTPUT_DIR="${OUTPUT_DIR:-$OUTPUT_ROOT/JiT-B16-Blurring}"
IMAGENET_PATH="$DATA_PATH"
mkdir -p "$OUTPUT_DIR"

torchrun \
    --nproc_per_node=${NPROC_PER_NODE} \
    --nnodes=${NNODES} \
    --node_rank=${NODE_RANK} \
    --rdzv_backend=c10d \
    --rdzv_endpoint=${MASTER_ADDR}:${MASTER_PORT} \
    --rdzv_conf timeout=600 \
    main_jit.py \
    --model JiT-B/16 \
    --proj_dropout 0.0 \
    --P_mean -0.8 --P_std 0.8 \
    --img_size 256 --noise_scale 1.0 \
    --batch_size 768 --blr 5e-5 \
    --epochs ${EPOCHS:-600} --warmup_epochs 5 \
    --gen_bsz 2048 --num_images 50000 \
    --cfg 1.0 --interval_min 0.1 --interval_max 1.0 \
    --use_blurring \
    --blur_shared_channels \
    --blur_schedule_hidden 256 \
    --blur_init_bias 2.0 \
    --lambda_mono 0.0 \
    --lambda_smooth 0.0 \
    --output_dir "${OUTPUT_DIR}" --resume "${OUTPUT_DIR}" \
    --data_path "${IMAGENET_PATH}" --online_eval \
    --wandb_project "${WANDB_PROJECT}" \
    --wandb_run_name JiT-B16-Blurring-vanilla-n${NNODES}
