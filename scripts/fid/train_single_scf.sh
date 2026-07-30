#!/bin/bash
# JiT-B/16 + Self-Consistent Flow (SCF) — ORIGINAL FID regularizer (2026-05-29).
# Enforces the linear-flow identity "velocity is constant along a trajectory" at
# the model's OWN self-generated next point (the off-manifold point the ODE
# sampler visits). Closes the exposure-bias gap + straightens the flow online.
# Two grad forwards (~2x step). Recipe matches baseline/xts; FID is the metric.
set -e
set -x

source "$(dirname "${BASH_SOURCE[0]}")/../common.sh"

OUTPUT_DIR="${OUTPUT_DIR:-$OUTPUT_ROOT/JiT-B16-scf-lam0.5-dmax0.2}"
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
    --use_scf --scf_lambda 0.5 --scf_delta_max 0.2 \
    --gen_bsz 2048 --num_images 50000 \
    --cfg 2.9 --interval_min 0.1 --interval_max 1.0 \
    --output_dir "${OUTPUT_DIR}" --resume "${OUTPUT_DIR}" \
    --data_path "${IMAGENET_PATH}" --online_eval \
    --wandb_project "${WANDB_PROJECT}" \
    --wandb_run_name JiT-B16-scf-lam0.5-dmax0.2
