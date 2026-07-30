#!/bin/bash
# AsymFlow V2 (Frequency view) — Time-dependent frequency cutoff.
#
# Setup:
#   - Network: standard JiT-B/16 (BottleneckPatchEmbed), no architectural change.
#   - Forward: standard z = t*x_0 + (1-t)*e.
#   - Subspace: rank(t) grows from `asymflow_min_rank` at t=0 (noisy end) to
#     `asymflow_rank` at t=1 (clean end), via the configured schedule.
#   - Schedule choice ('linear' / 'sqrt' / 'square') controls how fast the
#     low-pass band widens with t. Linear is the simplest; sqrt opens up faster
#     in low-noise regions (recommended starting point).
#   - Output recovery is identical to V1, just with M_t time-dependent.
#
# Justification for schedule defaults:
#   - At t=1 we want full rank (avoid 1/(1-t) blowup), so max_rank = P*P = 256.
#   - At t=0 we want only a few low frequencies (signal is noise-dominated), so
#     min_rank = 4 keeps DC + a couple of lowest AC components per channel.
#   - 'linear' = simplest schedule for first ablation.
set -e
set -x

source "$(dirname "${BASH_SOURCE[0]}")/../common.sh"

OUTPUT_DIR="${OUTPUT_DIR:-$OUTPUT_ROOT/JiT-B16-AsymFlow-V2-single}"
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
    --asymflow_variant v2 \
    --asymflow_rank 256 \
    --asymflow_min_rank 4 \
    --asymflow_schedule linear \
    --asymflow_shared_channels \
    --output_dir "${OUTPUT_DIR}" --resume "${OUTPUT_DIR}" \
    --data_path "${IMAGENET_PATH}" --online_eval \
    --wandb_project "${WANDB_PROJECT}" \
    --wandb_run_name JiT-B16-AsymFlow-V2-linear-min4
