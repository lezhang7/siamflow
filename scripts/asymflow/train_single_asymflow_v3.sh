#!/bin/bash
# AsymFlow V3 (Frequency view) — Time-dependent cutoff coupled with a blurring
# forward process that uses the same M_t.
#
# Setup:
#   - Network: standard JiT-B/16 (BottleneckPatchEmbed), no architectural change.
#     V3 deliberately uses the SAME network as V2 to isolate the "coupled forward"
#     effect. (If you want full conditioning on M_t via M_embedder, use the
#     existing --use_blurring path; V3 here is the minimal-change variant.)
#   - Forward: z = t * P_t(x_0) + (1-t) * e   (high freqs of x_0 zeroed by P_t).
#   - Subspace: same time-dependent low-freq mask as V2.
#   - The "(I - P_t) v = -(I - P_t) e" tail is high-freq noise only — the
#     network is encouraged (loss-wise) to predict zero there in expectation,
#     freeing capacity for the meaningful low-freq subspace.
#
# This is the variant that *cannot be replicated by AsymFlow paper's rank view*:
# it requires the forward process and the AsymFlow projection to share a
# frequency basis, which is unique to the DCT formulation.
set -e
set -x

source "$(dirname "${BASH_SOURCE[0]}")/../common.sh"

OUTPUT_DIR="${OUTPUT_DIR:-$OUTPUT_ROOT/JiT-B16-AsymFlow-V3-single}"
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
    --asymflow_variant v3 \
    --asymflow_rank 256 \
    --asymflow_min_rank 4 \
    --asymflow_schedule linear \
    --asymflow_shared_channels \
    --output_dir "${OUTPUT_DIR}" --resume "${OUTPUT_DIR}" \
    --data_path "${IMAGENET_PATH}" --online_eval \
    --wandb_project "${WANDB_PROJECT}" \
    --wandb_run_name JiT-B16-AsymFlow-V3-coupled-linear-min4
