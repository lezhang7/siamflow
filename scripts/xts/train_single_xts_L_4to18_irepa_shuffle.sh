#!/bin/bash
# Path C control — xts-asym-4to18 + iREPA conv-projector + spatial-norm + TOKEN SHUFFLE, L/16.
# Same full method as train_single_xts_L_4to18_irepa.sh but with --cross_timestep_shuffle_tokens:
# a FIXED random permutation of the N spatial tokens is applied to BOTH views before the conv
# projector. Per-token alignment correspondence is preserved; the conv 3x3 neighborhoods are
# scrambled (spatial locality destroyed, conv parameter count unchanged). Proves the iREPA conv
# gain comes from SPATIAL LOCALITY, not extra conv capacity. Build on the 4to18-irepa run.
set -e
set -x

source "$(dirname "${BASH_SOURCE[0]}")/../common.sh"

OUTPUT_DIR="${OUTPUT_DIR:-$OUTPUT_ROOT/JiT-L16-xts-4to18-irepa-shuffle}"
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
    --cross_timestep_shuffle_tokens \
    --gen_bsz 2048 --num_images 50000 \
    --cfg 2.4 --interval_min 0.1 --interval_max 1.0 \
    --output_dir "${OUTPUT_DIR}" --resume "${OUTPUT_DIR}" \
    --data_path "${IMAGENET_PATH}" --online_eval \
    --wandb_project "${WANDB_PROJECT}" \
    --wandb_run_name JiT-L16-xts-4to18-irepa-shuffle
