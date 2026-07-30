#!/bin/bash
# RET-C (Reference-Entropy Tilting, conv mode) on baseline JiT-L/16, sigma_max=0.05
# (lightest tilting). The null (label-dropped) branch regresses to a higher-entropy
# reference built by ADDING a unit-std low-frequency Gaussian field
# (x_tgt = x + sigma*xi), which provably TEMPERS via de Bruijn / EPI; the
# conditional branch stays byte-identical to baseline. Sampling unchanged. Bottom
# of the sigma sweep {0.05, 0.1, 0.2}.
set -e
set -x

source "$(dirname "${BASH_SOURCE[0]}")/../common.sh"

OUTPUT_DIR="${OUTPUT_DIR:-$OUTPUT_ROOT/JiT-L16-ret-conv-s05}"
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
    --use_ret \
    --ret_mode conv \
    --ret_lf_band 0.25 \
    --ret_max 0.05 \
    --ret_beta_a 2.0 \
    --gen_bsz 2048 --num_images 50000 \
    --cfg 2.4 --interval_min 0.1 --interval_max 1.0 \
    --output_dir "${OUTPUT_DIR}" --resume "${OUTPUT_DIR}" \
    --data_path "${IMAGENET_PATH}" --online_eval \
    --wandb_project "${WANDB_PROJECT}" \
    --wandb_run_name JiT-L16-ret-conv-s05
