#!/bin/bash
# From-scratch xts-4to18 + RET-S (option A): the encoder-free xts winner
# (student L4 -> teacher L18) STACKED with RET-S null-branch target broadening.
#
# RET is now wired INTO the single-view cross-timestep path (_forward_cross_timestep):
# the null (label-dropped) rows regress to a higher-entropy "broader" clean target
# x_tgt, and BOTH the student FM target and the teacher SSL view(s) use this SAME
# per-row x_tgt — so student & teacher align to the same law q on null rows, while
# CONDITIONAL rows stay byte-identical to the plain xts winner (scale==0 there).
#
# RET-S (conv mode) details:
#   - SPECTRAL AIM (--ret_kernel radial): smooth radial power-law profile
#     M = (1 + r2/r0^2)^(-beta/2) matched to the natural-image 1/f spectrum
#     (beta=1, r0=2.4 ~= 0.15*P for P=16).
#   - T-GATE (--ret_tgate_low 0.1 / --ret_tgate_delta 0.05): Hermite smoothstep
#     confines the null-branch broadening to the cfg guidance band; --interval_min
#     is set EQUAL to --ret_tgate_low (0.1) so broadening coincides with where cfg
#     guides. ZERO extra params; sampling unchanged; ret_max==0 reduces to plain xts.
set -e
set -x

source "$(dirname "${BASH_SOURCE[0]}")/../common.sh"

OUTPUT_DIR="${OUTPUT_DIR:-$OUTPUT_ROOT/JiT-L16-xts4to18-retS}"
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
    --use_ret \
    --ret_mode conv \
    --ret_kernel radial \
    --ret_beta 1.0 \
    --ret_r0 2.4 \
    --ret_tgate_low 0.1 \
    --ret_tgate_delta 0.05 \
    --ret_max 0.1 \
    --ret_beta_a 2.0 \
    --gen_bsz 2048 --num_images 50000 \
    --cfg 2.4 --interval_min 0.1 --interval_max 1.0 \
    --output_dir "${OUTPUT_DIR}" --resume "${OUTPUT_DIR}" \
    --data_path "${IMAGENET_PATH}" --online_eval \
    --wandb_project "${WANDB_PROJECT}" \
    --wandb_run_name JiT-L16-xts4to18-retS
