#!/bin/bash
# JiT-B/16 + Dispersive Loss (encoder-free FID regularizer, 2026-05-29).
# Repels intermediate features across the batch (InfoNCE w/o positives, Wang &
# He 2025). Single forward, no extra params — added to the standard JiT FM path.
# Recipe matches baseline/xts (batch 128, blr 5e-5, 600 epoch, cfg 2.9) for a
# clean FID delta. No --online_probe: FID is the target metric.
set -e
set -x

source "$(dirname "${BASH_SOURCE[0]}")/../common.sh"

OUTPUT_DIR="${OUTPUT_DIR:-$OUTPUT_ROOT/JiT-B16-dispersive-L6-lam0.5}"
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
    --batch_size 128 --blr 5e-5 \
    --epochs ${EPOCHS:-600} --warmup_epochs 5 \
    --grad_clip 1.0 \
    --use_dispersive --dispersive_layer 6 \
    --dispersive_lambda 0.5 --dispersive_tau 0.5 --dispersive_metric cosine \
    --gen_bsz 2048 --num_images 50000 \
    --cfg 2.9 --interval_min 0.1 --interval_max 1.0 \
    --output_dir "${OUTPUT_DIR}" --resume "${OUTPUT_DIR}" \
    --data_path "${IMAGENET_PATH}" --online_eval \
    --wandb_project "${WANDB_PROJECT}" \
    --wandb_run_name JiT-B16-dispersive-L6-lam0.5
