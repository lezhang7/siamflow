#!/bin/bash
# SMP-v2 CONTROL RAND on baseline JiT-L/16.
# Identical to the MAIN run EXCEPT --smp_random_d: D is a random-FROZEN denoiser
# (requires_grad=False, NEVER trained, gets NO gradient). The sampling pull still
# fires (beta=0.3) but reads a random-weight D. The SMP gain MUST vanish here —
# any gain over this arm is attributable to the LEARNED prior, not to the conv
# U-Net architecture / arbitrary smoothing.
# NOTE: with --smp_random_d the FM forward is byte-identical to baseline (D is
# never trained), so this also doubles as a baseline-trunk run that differs from
# baseline ONLY in the sampler reading a random D.
set -e
set -x

source "$(dirname "${BASH_SOURCE[0]}")/../common.sh"

OUTPUT_DIR="${OUTPUT_DIR:-$OUTPUT_ROOT/JiT-L16-smp-randD}"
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
    --use_smp \
    --smp_random_d \
    --smp_beta 0.3 \
    --smp_tau 0.6 \
    --smp_width 64 \
    --gen_bsz 2048 --num_images 50000 \
    --cfg 2.4 --interval_min 0.1 --interval_max 1.0 \
    --output_dir "${OUTPUT_DIR}" --resume "${OUTPUT_DIR}" \
    --data_path "${IMAGENET_PATH}" --online_eval \
    --wandb_project "${WANDB_PROJECT}" \
    --wandb_run_name JiT-L16-smp-randD
