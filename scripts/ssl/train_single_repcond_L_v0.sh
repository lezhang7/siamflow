#!/bin/bash
# JiT-L/16 + Representation-Conditioned Flow Matching (method ①, 2026-05-29).
# L/16 recipe matches the xts-L series: JiT-L/16, align layer 12, cfg 2.4,
# 600 epochs. RepCond runs TWO grad forwards per step (encoder view + denoiser
# view) -> ~2x activation memory of xts-L, so batch is dropped 128 -> 64 to fit
# (eff_batch 512, lr=1e-4). If memory allows, raise --batch_size back toward 96/128.
set -e
set -x

source "$(dirname "${BASH_SOURCE[0]}")/../common.sh"

OUTPUT_DIR="${OUTPUT_DIR:-$OUTPUT_ROOT/JiT-L16-repcond-L12-btl256-drop0.5}"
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
    --batch_size 64 --blr 5e-5 \
    --epochs ${EPOCHS:-600} --warmup_epochs 5 \
    --grad_clip 1.0 \
    --use_repcond \
    --repcond_align_layer 12 \
    --repcond_bottleneck_dim 256 \
    --repcond_noise_std 0.3 \
    --repcond_drop_prob 0.5 \
    --repcond_lambda_var 1.0 --repcond_var_gamma 1.0 \
    --gen_bsz 2048 --num_images 50000 \
    --cfg 2.4 --interval_min 0.1 --interval_max 1.0 \
    --output_dir "${OUTPUT_DIR}" --resume "${OUTPUT_DIR}" \
    --online_probe --probe_freq 200 --probe_align_layer 12 \
    --data_path "${IMAGENET_PATH}" --online_eval \
    --wandb_project "${WANDB_PROJECT}" \
    --wandb_run_name JiT-L16-repcond-L12-btl256-drop0.5
