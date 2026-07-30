#!/bin/bash
# Path A — Self-Flow heterogeneous per-token noise (dual-timestep), L/16, mask ratio 0.5.
# A subset of patch tokens is noised at a NOISIER per-token timestep on the SAME FM
# forward; per-token velocity target (= x - e) keeps every token anchored (no FM
# starvation). The only lever with external evidence of beating the shared-trunk
# +0.1 ceiling (Self-Flow masking ~doubles SRA's gain). Sampling unchanged.
# Compare vs baseline JiT-L/16 (2.36) and vs xts-asym-4to18 (2.18).
set -e
set -x

source "$(dirname "${BASH_SOURCE[0]}")/../common.sh"

OUTPUT_DIR="${OUTPUT_DIR:-$OUTPUT_ROOT/JiT-L16-selfflow-r50}"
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
    --use_selfflow \
    --selfflow_mask_ratio 0.5 \
    --gen_bsz 2048 --num_images 50000 \
    --cfg 2.4 --interval_min 0.1 --interval_max 1.0 \
    --output_dir "${OUTPUT_DIR}" --resume "${OUTPUT_DIR}" \
    --data_path "${IMAGENET_PATH}" --online_eval \
    --wandb_project "${WANDB_PROJECT}" \
    --wandb_run_name JiT-L16-selfflow-r50
