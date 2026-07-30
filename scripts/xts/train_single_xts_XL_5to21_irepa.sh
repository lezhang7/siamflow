#!/bin/bash
# Path C (XL, single B200 node) — xts-asym + iREPA conv-projector + spatial-norm, JiT-XL/16.
# Scale-up of the L/16 iREPA winner (FID 2.129) to JiT-XL/16 (DiT-XL spec:
# depth=28, hidden=1152, heads=16). XL OOMs on a single 8xH100 node; a single
# 8xB200 node (~180GB/GPU) has the headroom to keep the FULL L recipe intact:
#   global batch = 128 * 8 = 1024  (== the L run)
#   absolute lr  = 2e-4  (blr 5e-5) (== the L run)
# iREPA (ICLR 2026): spatial structure (not semantics) drives REPA. SSL head uses a
# spatial conv projector (1x1 -> GELU -> 3x3) + spatial-norm on the alignment target.
# Touches ONLY the auxiliary head (rides the same FM forward -> conditioning never
# starved). Align layers scaled from L 4to18 (over 24 blocks) to XL 5to21 (28 blocks).
set -e
set -x

source "$(dirname "${BASH_SOURCE[0]}")/../common.sh"

OUTPUT_DIR="${OUTPUT_DIR:-$OUTPUT_ROOT/JiT-XL16-xts-5to21-irepa}"
IMAGENET_PATH="$DATA_PATH"
mkdir -p "$OUTPUT_DIR"

torchrun \
    --standalone \
    --nproc_per_node=${NPROC_PER_NODE} \
    main_jit.py \
    --model JiT-XL/16 \
    --proj_dropout 0.2 \
    --P_mean -0.8 --P_std 0.8 \
    --img_size 256 --noise_scale 1.0 \
    --batch_size 128 --blr 5e-5 \
    --epochs ${EPOCHS:-600} --warmup_epochs 5 \
    --grad_clip 1.0 \
    --grad_checkpointing \
    --use_cross_timestep \
    --cross_timestep_align_layer 5 \
    --cross_timestep_align_layer_teacher 21 \
    --cross_timestep_lambda_ssl 0.5 \
    --cross_timestep_lambda_var 1.0 \
    --cross_timestep_var_gamma 1.0 \
    --cross_timestep_conv_proj \
    --cross_timestep_spatial_norm \
    --gen_bsz 128 --num_images 50000 \
    --cfg 2.2 --interval_min 0.1 --interval_max 1.0 \
    --output_dir "${OUTPUT_DIR}" --resume "${OUTPUT_DIR}" \
    --data_path "${IMAGENET_PATH}" --online_eval \
    --wandb_project "${WANDB_PROJECT}" \
    --wandb_run_name JiT-XL16-xts-5to21-irepa-b200
