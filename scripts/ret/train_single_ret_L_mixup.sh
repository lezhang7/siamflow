#!/bin/bash
# RET mixup-mode ablation on baseline JiT-L/16, ret_max=0.1. The null
# (label-dropped) branch regresses to a whole-image Beta(2,2)*0.1 mixup of two
# clean images (x_tgt = (1-lambda)*x + lambda*x[perm]). This is the REGIME-DEPENDENT
# operator that SHARPENS the reference at large lambda/large t; kept ONLY as the
# ablation control for the monotonicity sub-prediction (mixup should show
# mid-sweep sharpening; conv should be monotone). Conditional branch byte-identical
# to baseline; sampling unchanged.
set -e
set -x

source "$(dirname "${BASH_SOURCE[0]}")/../common.sh"

OUTPUT_DIR="${OUTPUT_DIR:-$OUTPUT_ROOT/JiT-L16-ret-mixup-r10}"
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
    --use_ret \
    --ret_mode mixup \
    --ret_max 0.1 \
    --ret_beta_a 2.0 \
    --gen_bsz 2048 --num_images 50000 \
    --cfg 2.4 --interval_min 0.1 --interval_max 1.0 \
    --output_dir "${OUTPUT_DIR}" --resume "${OUTPUT_DIR}" \
    --data_path "${IMAGENET_PATH}" --online_eval \
    --wandb_project "${WANDB_PROJECT}" \
    --wandb_run_name JiT-L16-ret-mixup-r10
