#!/bin/bash
# SRA reproduction in JiT pixel-space pipeline. Settings adapted from SRA paper
# (arXiv:2505.02831v5) defaults for SiT-B: align 3→8, EMA α=0.9999, k~U(0,0.2),
# shared trajectory (same noise), no VICReg, λ_sa=0.2.
# This is the head-to-head SRA comparison row in the ablation table.
set -e
set -x

source "$(dirname "${BASH_SOURCE[0]}")/../common.sh"

OUTPUT_DIR="${OUTPUT_DIR:-$OUTPUT_ROOT/JiT-L16-xts-sra-repro}"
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
    --cross_timestep_lambda_ssl 0.2 \
    --cross_timestep_lambda_var 0.0 \
    --cross_timestep_var_gamma 1.0 \
    --cross_timestep_use_ema_teacher \
    --cross_timestep_ema_decay 0.9999 \
    --cross_timestep_shared_noise \
    --cross_timestep_t_gap_max 0.2 \
    --gen_bsz 2048 --num_images 50000 \
    --cfg 2.4 --interval_min 0.1 --interval_max 1.0 \
    --output_dir "${OUTPUT_DIR}" --resume "${OUTPUT_DIR}" \
    --online_probe --probe_freq 200 \
    --data_path "${IMAGENET_PATH}" --online_eval \
    --wandb_project "${WANDB_PROJECT}" \
    --wandb_run_name JiT-L16-xts-sra-repro
