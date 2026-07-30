#!/bin/bash
# JiT-L/16 + DINO/SwAV prototype-clustering SSL (method ②, 2026-05-29).
# L/16 recipe matches the xts-L series: JiT-L/16, align layer 12 (midpoint of
# depth-24), cfg 2.4, batch=128, blr=5e-5, 600 epochs. Same memory profile as
# xts-L (1 grad + 1 no_grad forward), so batch 128 fits.
set -e
set -x

source "$(dirname "${BASH_SOURCE[0]}")/../common.sh"

OUTPUT_DIR="${OUTPUT_DIR:-$OUTPUT_ROOT/JiT-L16-dino-L12-ssl0.5-K4096}"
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
    --use_dino \
    --dino_align_layer 12 \
    --dino_lambda_ssl 0.5 \
    --dino_n_prototypes 4096 \
    --dino_sinkhorn_eps 0.05 --dino_sinkhorn_iters 3 \
    --dino_student_temp 0.1 \
    --gen_bsz 2048 --num_images 50000 \
    --cfg 2.4 --interval_min 0.1 --interval_max 1.0 \
    --output_dir "${OUTPUT_DIR}" --resume "${OUTPUT_DIR}" \
    --online_probe --probe_freq 200 --probe_align_layer 12 \
    --data_path "${IMAGENET_PATH}" --online_eval \
    --wandb_project "${WANDB_PROJECT}" \
    --wandb_run_name JiT-L16-dino-L12-ssl0.5-K4096
