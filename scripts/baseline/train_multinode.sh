#!/bin/bash
# Multi-node launcher for JiT-DCT training on the cluster.
# Assumes $DATA_PATH/train is populated and the deps in requirements.txt are installed.
set -e
set -x

source "$(dirname "${BASH_SOURCE[0]}")/../common.sh"

# Experiment layout
OUTPUT_DIR="${OUTPUT_DIR:-$OUTPUT_ROOT/JiT-B16-DCT-sparsity0.5}"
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
    --use_dct \
    --gate_mode sigmoid \
    --gate_bias_init 2.0 \
    --target_sparsity 0.5 \
    --rate_lambda_init 0.0 \
    --rate_lambda_lr 0.01 \
    --rate_lambda_max 10.0 \
    --rate_warmup_iters 2000 \
    --dct_gate_hidden 256 \
    --output_dir "${OUTPUT_DIR}" --resume "${OUTPUT_DIR}" \
    --data_path "${IMAGENET_PATH}" --online_eval \
    --wandb_project "${WANDB_PROJECT}" \
    --wandb_run_name JiT-B16-DCT-sparsity0.5-n${NNODES}
