#!/bin/bash
# AsymFlow V1 (Frequency view) — Static low-frequency DCT subspace.
#
# Setup:
#   - Network: standard JiT-B/16 (BottleneckPatchEmbed), no architectural change.
#   - Forward: standard z = t*x_0 + (1-t)*e.
#   - Subspace: top `asymflow_rank` low-radial-frequency DCT positions per channel
#     (static, time-independent, hard binary mask).
#   - Network output is reinterpreted as v_A (asymmetric velocity prediction) and
#     converted to v via util/asymflow.asymflow_recovery_v.
#
# Hyperparameters mirror train_single_baseline.sh; only AsymFlow flags differ.
# Default rank=8 ≈ AsymFlow paper's r=8 sweet spot (per channel here).
set -e
set -x

source "$(dirname "${BASH_SOURCE[0]}")/../common.sh"

OUTPUT_DIR="${OUTPUT_DIR:-$OUTPUT_ROOT/JiT-B16-AsymFlow-V1-single}"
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
    --batch_size 768 --blr 8.3e-6 \
    --epochs ${EPOCHS:-600} --warmup_epochs 5 \
    --grad_clip 1.0 \
    --gen_bsz 2048 --num_images 50000 \
    --cfg 2.9 --interval_min 0.1 --interval_max 1.0 \
    --use_asymflow \
    --asymflow_variant v1 \
    --asymflow_rank 8 \
    --asymflow_shared_channels \
    --output_dir "${OUTPUT_DIR}" --resume "${OUTPUT_DIR}" \
    --data_path "${IMAGENET_PATH}" --online_eval \
    --wandb_project "${WANDB_PROJECT}" \
    --wandb_run_name JiT-B16-AsymFlow-V1-r8
