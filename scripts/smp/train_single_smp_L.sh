#!/bin/bash
# SMP-v2 (Self-supervised Manifold Pull) MAIN run on baseline JiT-L/16.
# Co-trains a tiny, gradient-ISOLATED, encoder-free, teacher-free denoising
# autoencoder D on the SAME clean ImageNet, and at sampling ONLY adds a bounded
# image-space pull D(x_pred_g)-x_pred_g (gated to t>tau) to the guided velocity.
# The trunk FM forward and class conditioning are BYTE-IDENTICAL to baseline
# (no ret / no xts); D's gradient never touches the trunk and vice-versa.
# This run trains D co-trained and online-evals at beta=0.3.
#
# SAMPLING-ONLY CONTROLS on THIS trained checkpoint (run after training finishes):
#   - CONTROL SIGN (anti-pull, must WORSEN FID): scripts/smp/eval_smp_L_sign.sh
#                  (--evaluate_gen --smp_beta -0.3, --resume this OUTPUT_DIR)
#   - CONTROL beta=0 (sanity, must EQUAL baseline FID): scripts/smp/eval_smp_L_beta0.sh
#                  (--evaluate_gen --smp_beta 0.0, --resume this OUTPUT_DIR)
# These use the codebase's eval-only path (--evaluate_gen in main_jit.py: load the
# resumed checkpoint -> evaluate() once -> exit). They re-evaluate the SAME D + trunk
# weights with only --smp_beta changed, so they are pure sampling-time sweeps.
set -e
set -x

source "$(dirname "${BASH_SOURCE[0]}")/../common.sh"

OUTPUT_DIR="${OUTPUT_DIR:-$OUTPUT_ROOT/JiT-L16-smp}"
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
    --smp_beta 0.3 \
    --smp_tau 0.6 \
    --smp_lambda 1.0 \
    --smp_gamma 0.5 \
    --smp_width 64 \
    --smp_corrupt_lo 0.6 \
    --smp_corrupt_hi 1.0 \
    --gen_bsz 2048 --num_images 50000 \
    --cfg 2.4 --interval_min 0.1 --interval_max 1.0 \
    --output_dir "${OUTPUT_DIR}" --resume "${OUTPUT_DIR}" \
    --data_path "${IMAGENET_PATH}" --online_eval \
    --wandb_project "${WANDB_PROJECT}" \
    --wandb_run_name JiT-L16-smp
