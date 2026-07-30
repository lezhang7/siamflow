#!/bin/bash
# iREPA-head LAYER SWEEP — xts + iREPA conv-projector + spatial-norm, L/16.
# Byte-identical to scripts/xts/train_single_xts_L_4to18_irepa.sh EXCEPT the student/teacher
# align layers, the run name, and the output dir are read from env vars LS (student) and LT
# (teacher). Everything else (P_mean, lambdas, --cross_timestep_conv_proj/--spatial_norm,
# cfg/interval, epochs, gen settings, ...) is unchanged, so this is a MATCHED sweep of the
# final (iREPA) config's alignment geometry — the one axis never swept with the iREPA head
# (the 10-point June sweep was MLP-core only). Anchor: 4->18 = 2.129 (already run).
set -e
set -x

source "$(dirname "${BASH_SOURCE[0]}")/../common.sh"

# --- layer pair from env: student LS -> teacher LT (default = the 4->18 headline) ---
LS=${LS:-4}
LT=${LT:-18}
RUN_NAME=JiT-L16-xts-${LS}to${LT}-irepa
OUTPUT_DIR="${OUTPUT_DIR:-$OUTPUT_ROOT/${RUN_NAME}}"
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
    --cross_timestep_align_layer ${LS} \
    --cross_timestep_align_layer_teacher ${LT} \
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
    --wandb_run_name ${RUN_NAME}
