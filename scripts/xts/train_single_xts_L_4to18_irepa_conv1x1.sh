#!/bin/bash
# T0-4 (kernel control): conv 1x1 — full iREPA xts-4to18 config (= 2.13) with the
# conv projector's second conv made 1x1 (--cross_timestep_conv_kernel 1), keeping BOTH
# --cross_timestep_conv_proj and --cross_timestep_spatial_norm. Removes the conv's
# spatial mixing (the 3x3 -> 1x1) while preserving everything else — controls whether
# the iREPA gain comes from spatial mixing or merely the channel-mixing conv head.
# Else identical to train_single_xts_L_4to18_irepa.sh.
set -e
set -x

source "$(dirname "${BASH_SOURCE[0]}")/../common.sh"

OUTPUT_DIR="${OUTPUT_DIR:-$OUTPUT_ROOT/JiT-L16-xts4to18-irepa-conv1x1}"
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
    --cross_timestep_align_layer 4 \
    --cross_timestep_align_layer_teacher 18 \
    --cross_timestep_lambda_ssl 0.5 \
    --cross_timestep_lambda_var 1.0 \
    --cross_timestep_var_gamma 1.0 \
    --cross_timestep_conv_proj \
    --cross_timestep_spatial_norm \
    --cross_timestep_conv_kernel 1 \
    --gen_bsz 2048 --num_images 50000 \
    --cfg 2.4 --interval_min 0.1 --interval_max 1.0 \
    --output_dir "${OUTPUT_DIR}" --resume "${OUTPUT_DIR}" \
    --data_path "${IMAGENET_PATH}" --online_eval \
    --wandb_project "${WANDB_PROJECT}" \
    --wandb_run_name JiT-L16-xts4to18-irepa-conv1x1
