#!/bin/bash
# JEPA-Flow B/16 FALSIFIER (config3): identical to sentinel but masked positions KEEP content (no sentinel) -> should collapse to plain xts. If FID==sentinel, true masking adds nothing.
set -e
set -x

source "$(dirname "${BASH_SOURCE[0]}")/../common.sh"

OUTPUT_DIR="${OUTPUT_DIR:-$OUTPUT_ROOT/JiT-B16-jepa-3to8-keepcontent-R0.5}"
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
    --use_cross_timestep \
    --cross_timestep_align_layer 3 \
    --cross_timestep_align_layer_teacher 8 \
    --cross_timestep_lambda_ssl 0.5 \
    --cross_timestep_lambda_var 1.0 \
    --cross_timestep_var_gamma 1.0 \
    --use_jepa_flow \
    --jepa_mask_ratio 0.5 \
    --lambda_jepa 0.5 \
    --jepa_student_layer 8 \
    --jepa_teacher_layer 10 \
    --jepa_keep_content \
    --gen_bsz 2048 --num_images 50000 \
    --cfg 2.9 --interval_min 0.1 --interval_max 1.0 \
    --output_dir "${OUTPUT_DIR}" --resume "${OUTPUT_DIR}" \
    --data_path "${IMAGENET_PATH}" --online_eval \
    --wandb_project "${WANDB_PROJECT}" \
    --wandb_run_name JiT-B16-jepa-3to8-keepcontent-R0.5
