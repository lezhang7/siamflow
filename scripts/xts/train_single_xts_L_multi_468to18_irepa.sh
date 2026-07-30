#!/bin/bash
# MULTI-LAYER alignment on the STUDENT axis — {4,6,8} -> 18, iREPA head, L/16.
#
# Three-point version of the student-axis spread (see
# train_single_xts_L_multi_46to18_irepa.sh for the sweep evidence that the student
# axis carries 5x the spread of the teacher axis). Blocks 4, 6 and 8 all align to
# teacher block 18, each through its own head, losses averaged.
#
# Read together with the 2-point version: if {4,6} helps but {4,6,8} does not,
# the gain saturates and block 8 (2.270 alone, the worst of the three) is diluting
# the average. If both help, the mechanism is genuinely multi-scale.
#
# Everything else is byte-identical to train_single_xts_L_4to18_irepa.sh.
set -e
set -x

source "$(dirname "${BASH_SOURCE[0]}")/../common.sh"

OUTPUT_DIR="${OUTPUT_DIR:-$OUTPUT_ROOT/JiT-L16-xts-multi-468to18-irepa}"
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
    --grad_checkpointing \
    --use_cross_timestep \
    --cross_timestep_align_layers 4,6,8 \
    --cross_timestep_align_layers_teacher 18,18,18 \
    --cross_timestep_lambda_ssl 0.5 \
    --cross_timestep_lambda_var 1.0 \
    --cross_timestep_var_gamma 1.0 \
    --cross_timestep_conv_proj \
    --cross_timestep_spatial_norm \
    --gen_bsz 2048 --num_images 50000 \
    --cfg 2.4 --interval_min 0.1 --interval_max 1.0 \
    --output_dir "${OUTPUT_DIR}" --resume "${OUTPUT_DIR}" \
    --data_path "${IMAGENET_PATH}" --online_eval \
    --wandb_project "${WANDB_PROJECT}" \
    --wandb_run_name JiT-L16-xts-multi-468to18-irepa
