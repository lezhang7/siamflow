#!/bin/bash
# SMP-v2 CONTROL SIGN (anti-pull) — SAMPLING-ONLY sweep on the MAIN trained ckpt.
# This is NOT a fresh training run: it uses the eval-only path (--evaluate_gen in
# main_jit.py loads checkpoint-last.pth from --resume, runs evaluate() ONCE, then
# returns). It re-evaluates the SAME D + trunk weights produced by the MAIN run
# (scripts/smp/train_single_smp_L.sh) with only --smp_beta flipped to -0.3.
# PREDICTION (load-bearing, REPLACES the score theorem): anti-pull must WORSEN FID,
# confirming D(x)-x is the FID-LOWERING density direction.
#
# IMPORTANT: --resume points at the MAIN run's OUTPUT_DIR so its checkpoint-last.pth
# (trunk + co-trained D + EMA) is loaded. --output_dir is a fresh dir for this eval's
# logs only. All D-architecture flags (--smp_width etc.) MUST match the MAIN run so
# the smp_net state_dict loads.
set -e
set -x

source "$(dirname "${BASH_SOURCE[0]}")/../common.sh"

# Resume the MAIN run's trained checkpoint (trunk + co-trained D + EMA).
MAIN_DIR="${MAIN_DIR:-$OUTPUT_ROOT/JiT-L16-smp}"
OUTPUT_DIR="${OUTPUT_DIR:-$OUTPUT_ROOT/JiT-L16-smp-sign}"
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
    --epochs 600 --warmup_epochs 5 \
    --grad_clip 1.0 \
    --use_smp \
    --smp_beta -0.3 \
    --smp_tau 0.6 \
    --smp_lambda 1.0 \
    --smp_gamma 0.5 \
    --smp_width 64 \
    --smp_corrupt_lo 0.6 \
    --smp_corrupt_hi 1.0 \
    --evaluate_gen \
    --gen_bsz 2048 --num_images 50000 \
    --cfg 2.4 --interval_min 0.1 --interval_max 1.0 \
    --output_dir "${OUTPUT_DIR}" --resume "${MAIN_DIR}" \
    --data_path "${IMAGENET_PATH}" --online_eval \
    --wandb_project "${WANDB_PROJECT}" \
    --wandb_run_name JiT-L16-smp-sign
