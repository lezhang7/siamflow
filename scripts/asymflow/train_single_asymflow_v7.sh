#!/bin/bash
# AsymFlow V7 — Boundary-Vanishing AsymFlow.
#
# Key idea: design rank(t) so that the orthogonal complement (I - P_t) shrinks
# to ZERO as t -> 1. Then the 1/(1-t) blowup in the recovery formula is
# multiplied by the zero complement and never explodes.
#
# Schedule (boundary):
#   rank(t) = r_min                                       for t <= t_star
#   rank(t) = r_min + (D - r_min) * (t - t_star)/(1 - t_star)   for t > t_star
#   At t = 1:  rank = D = P^2 = 256  ->  P = I  ->  recovery = v_A (no division).
#
# This is the FIRST V variant where the boundary is structurally stable; we run
# this WITH the standard t_eps=0.05 clamp. A separate ablation (v7_no_clamp.sh)
# turns off the clamp entirely (t_eps=0) and tests boundary stability without
# any safety net.
set -e
set -x

source "$(dirname "${BASH_SOURCE[0]}")/../common.sh"

OUTPUT_DIR="${OUTPUT_DIR:-$OUTPUT_ROOT/JiT-B16-AsymFlow-V7-tstar0.9-single}"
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
    --batch_size 768 --blr 8.3e-6 \
    --epochs ${EPOCHS:-600} --warmup_epochs 5 \
    --grad_clip 1.0 \
    --t_eps 5e-2 \
    --gen_bsz 2048 --num_images 50000 \
    --cfg 2.9 --interval_min 0.1 --interval_max 1.0 \
    --use_asymflow \
    --asymflow_variant v7 \
    --asymflow_rank 256 \
    --asymflow_min_rank 8 \
    --asymflow_t_star 0.9 \
    --asymflow_shared_channels \
    --output_dir "${OUTPUT_DIR}" --resume "${OUTPUT_DIR}" \
    --data_path "${IMAGENET_PATH}" --online_eval \
    --wandb_project "${WANDB_PROJECT}" \
    --wandb_run_name JiT-B16-AsymFlow-V7-boundary-tstar0.9-min8
