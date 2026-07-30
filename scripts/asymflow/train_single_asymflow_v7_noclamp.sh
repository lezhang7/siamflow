#!/bin/bash
# AsymFlow V7 — Boundary-Vanishing AsymFlow, NO CLAMP variant.
#
# Same as V7 but with --t_eps 0 (clamp DISABLED). The boundary-vanishing
# schedule should make the 1/(1-t) blowup harmless on its own (because
# (I-P_t) -> 0 as t -> 1), so this variant tests that claim:
#
#   AsymFlow paper Table 1:
#     JiT       w/  clamp:  1.86  ->  w/o clamp:  3.27   (delta 1.41)
#     AsymFlow  w/  clamp:  1.76  ->  w/o clamp:  2.28   (delta 0.52)
#
#   Our V1-r8 + similar test would be a baseline; V7 should ideally show
#   no degradation when clamp is removed (delta ~ 0), confirming that
#   "boundary vanishing" structurally eliminates the clamp dependency.
#
# Pair this with train_single_asymflow_v7.sh (with clamp) to ablate.
set -e
set -x

source "$(dirname "${BASH_SOURCE[0]}")/../common.sh"

OUTPUT_DIR="${OUTPUT_DIR:-$OUTPUT_ROOT/JiT-B16-AsymFlow-V7-noclamp-single}"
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
    --t_eps 0.0 \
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
    --wandb_run_name JiT-B16-AsymFlow-V7-noclamp-tstar0.9-min8
