#!/bin/bash
# JiT-B/16 + Representation-Conditioned Flow Matching (method ①, 2026-05-29).
# A global bottlenecked representation r extracted from a cleaner view conditions
# the denoising of a noisier view; FM loss flows back through r, forcing the
# align-layer features (what the probe reads) to be semantic. r-dropout keeps a
# null path so sampling reduces to the baseline class-conditional JiT (FID parity).
# Recipe matches the xts / dino runs (batch=128, blr=5e-5, 600 epochs).
#
# NOTE: this path runs TWO grad forwards per step (encoder view + denoiser view),
# so it is ~1.7-2x the xts step cost. Lower --batch_size to 96 if OOM at 256^2.
set -e
set -x

source "$(dirname "${BASH_SOURCE[0]}")/../common.sh"

OUTPUT_DIR="${OUTPUT_DIR:-$OUTPUT_ROOT/JiT-B16-repcond-L6-btl256-drop0.5}"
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
    --use_repcond \
    --repcond_align_layer 6 \
    --repcond_bottleneck_dim 256 \
    --repcond_noise_std 0.3 \
    --repcond_drop_prob 0.5 \
    --repcond_lambda_var 1.0 --repcond_var_gamma 1.0 \
    --gen_bsz 2048 --num_images 50000 \
    --cfg 2.9 --interval_min 0.1 --interval_max 1.0 \
    --output_dir "${OUTPUT_DIR}" --resume "${OUTPUT_DIR}" \
    --online_probe --probe_freq 200 --probe_align_layer 6 \
    --data_path "${IMAGENET_PATH}" --online_eval \
    --wandb_project "${WANDB_PROJECT}" \
    --wandb_run_name JiT-B16-repcond-L6-btl256-drop0.5
