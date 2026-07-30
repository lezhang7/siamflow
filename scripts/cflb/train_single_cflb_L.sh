#!/bin/bash
# CFLB (Class-Free Local Builder), L/16 — headline decisive cell (CFLB ALONE).
# Defer ALL class injection (in-context tokens AND early adaLN-y) to block 16, so
# the early backbone is a label-unconditional local-structure builder.
# F1/iREPA: early global semantics HURT generation; local spatial structure drives it.
# Compare vs baseline JiT-L/16 (2.36). NO cross-timestep here (isolates the structural lever).
set -e
set -x

source "$(dirname "${BASH_SOURCE[0]}")/../common.sh"

OUTPUT_DIR="${OUTPUT_DIR:-$OUTPUT_ROOT/JiT-L16-cflb-late16}"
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
    --in_context_late 16 \
    --gen_bsz 2048 --num_images 50000 \
    --cfg 2.4 --interval_min 0.1 --interval_max 1.0 \
    --output_dir "${OUTPUT_DIR}" --resume "${OUTPUT_DIR}" \
    --data_path "${IMAGENET_PATH}" --online_eval \
    --wandb_project "${WANDB_PROJECT}" \
    --wandb_run_name JiT-L16-cflb-late16
