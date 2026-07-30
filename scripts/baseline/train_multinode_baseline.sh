#!/bin/bash
# JiT-B/16 baseline (no DCT) — multi-node launcher.
# Hyperparameters identical to the JiT paper; run this alongside train_multinode.sh (DCT) for A/B.
set -e
set -x

source "$(dirname "${BASH_SOURCE[0]}")/../common.sh"

OUTPUT_DIR="${OUTPUT_DIR:-$OUTPUT_ROOT/JiT-B16-baseline}"
IMAGENET_PATH="$DATA_PATH"
mkdir -p "$OUTPUT_DIR"

# Linear LR scaling: target absolute lr = 2e-4 (matches official JiT-B/16 with bs=128*8=1024).
# absolute_lr = blr * (per_gpu_bs * total_gpus) / 256  =>  blr = 2e-4 * 256 / (768 * NPROC_PER_NODE * NNODES)
TOTAL_GPUS=$((NPROC_PER_NODE * NNODES))
BLR=$(python3 -c "print(2e-4 * 256 / (768 * $TOTAL_GPUS))")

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
    --batch_size 768 --blr $BLR \
    --epochs ${EPOCHS:-600} --warmup_epochs 5 \
    --grad_clip 1.0 \
    --gen_bsz 2048 --num_images 50000 \
    --cfg 2.9 --interval_min 0.1 --interval_max 1.0 \
    --output_dir "${OUTPUT_DIR}" --resume "${OUTPUT_DIR}" \
    --data_path "${IMAGENET_PATH}" --online_eval \
    --wandb_project "${WANDB_PROJECT}" \
    --wandb_run_name JiT-B16-baseline-n${NNODES}
