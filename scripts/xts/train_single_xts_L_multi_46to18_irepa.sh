#!/bin/bash
# MULTI-LAYER alignment on the STUDENT axis — {4,6} -> 18, iREPA head, L/16.
#
# Motivated by the 8-point iREPA layer sweep, which separated the two axes:
#   student axis (teacher fixed 18): 2->2.255  4->2.237  6->2.180  8->2.270  12->2.394
#       => spread 0.214, single-peaked at 6
#   teacher axis (student fixed 4):  12->2.247  18->2.237  24->2.277
#       => spread 0.040, essentially flat
# The student depth is ~5x more consequential than the teacher depth. So a
# multi-layer variant should spread over the STUDENT axis and hold the teacher
# fixed, not spread over both. This run aligns student blocks 4 and 6 to the SAME
# teacher block 18, each pair through its own head, losses averaged (so lambda_ssl
# keeps its single-pair scale).
#
# Contrast with scripts/xts/train_single_xts_L_multi_4_6to18_20.sh, which spreads
# over BOTH axes ({4,6}->{18,20}) and uses the older MLP head; that one is not
# matched to the 2.13 configuration and spends a second head on the flat axis.
#
# Everything else is byte-identical to train_single_xts_L_4to18_irepa.sh.
set -e
set -x

source "$(dirname "${BASH_SOURCE[0]}")/../common.sh"

OUTPUT_DIR="${OUTPUT_DIR:-$OUTPUT_ROOT/JiT-L16-xts-multi-46to18-irepa}"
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
    --cross_timestep_align_layers 4,6 \
    --cross_timestep_align_layers_teacher 18,18 \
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
    --wandb_run_name JiT-L16-xts-multi-46to18-irepa
