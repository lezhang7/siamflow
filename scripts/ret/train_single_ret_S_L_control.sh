#!/bin/bash
# RET-S FRONTIER-ESCAPE CONTROL arm on baseline JiT-L/16.
# Identical to train_single_ret_S_L.sh EXCEPT:
#   - --ret_kernel hardband : shipped HARD isotropic low-pass band (RET-C), NOT the
#                             smooth radial power-law spectral aim.
#   - NO t-gate             : --ret_tgate_low 0.0 (so the Hermite smoothstep is 1
#                             everywhere -> broadening over the full t range) and
#                             --interval_min 0.0 (cfg guidance band matches: no gate).
# Injected entropy is MATCHED (--ret_max 0.1) so this ablation isolates the
# spectral-aim + t-gate mechanism of RET-S from generic broadening: any FID gain of
# RET-S over this arm is attributable to the spectral shape + guidance-band gating,
# not to simply adding more low-frequency noise to the null target.
set -e
set -x

source "$(dirname "${BASH_SOURCE[0]}")/../common.sh"

OUTPUT_DIR="${OUTPUT_DIR:-$OUTPUT_ROOT/JiT-L16-ret-S-control}"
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
    --ret_kernel hardband \
    --ret_lf_band 0.25 \
    --ret_tgate_low 0.0 \
    --ret_tgate_delta 0.05 \
    --ret_max 0.1 \
    --ret_beta_a 2.0 \
    --gen_bsz 2048 --num_images 50000 \
    --cfg 2.4 --interval_min 0.0 --interval_max 1.0 \
    --output_dir "${OUTPUT_DIR}" --resume "${OUTPUT_DIR}" \
    --data_path "${IMAGENET_PATH}" --online_eval \
    --wandb_project "${WANDB_PROJECT}" \
    --wandb_run_name JiT-L16-ret-S-control
