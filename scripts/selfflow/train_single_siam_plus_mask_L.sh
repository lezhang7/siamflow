#!/bin/bash
# SiamFlow + Self-Flow masking — does intra-image masking IMPROVE our 2.13?
#
# This is the stacking arm. It keeps everything that makes SiamFlow work and swaps
# ONLY the student's view construction:
#   SiamFlow (2.13) : student = image uniformly noised at t_s
#   this run        : student = image with HETEROGENEOUS per-token noise (a subset
#                     of patch tokens at the noisier draw), i.e. Self-Flow's
#                     Dual-Timestep Scheduling
# Kept from SiamFlow: the timestep PAIRING (t_s, then teacher at t_s + U*(1-t_s),
# guaranteeing a cleaner teacher over the full range), lambda_ssl 0.5, the
# conv-proj + spatial-norm head, layer pair 4->18, stop-grad teacher, VICReg.
#
# The teacher's t_s+U*(1-t_s) draw is used for the ALIGNMENT ONLY and never enters
# the generative loss, exactly as in SiamFlow. The student's unmasked tokens sit AT
# t_s (bit-identical to SiamFlow's student view) and only the masked minority is
# pushed noisier into (0, t_s). adaLN therefore still sees E[t]=0.331, matching
# baseline and SiamFlow; only the per-token marginal moves (0.289 at R_M=0.25),
# which IS the masking and is the intended difference.
#
# WHY this arm exists separately from the faithful reproduction: Self-Flow draws its
# two timesteps INDEPENDENTLY, so the teacher is only cleaner on average and the gap
# is uncontrolled. Our gap ablation is the single most consequential knob we
# measured (full-range 2.18 vs narrow-gap 3.69), so conflating "masked student view"
# with "independent timestep draws" would leave the result uninterpretable. This run
# changes the view; the faithful runs change both.
#
# READ: beats 2.13 -> masking adds something our whole-image two-view construction
# lacks, and the two mechanisms are complementary. At or above 2.13 -> intra-image
# masking brings nothing once a full-range cross-timestep alignment is present, which
# is itself the interesting negative for the paper.
set -e
set -x

source "$(dirname "${BASH_SOURCE[0]}")/../common.sh"

OUTPUT_DIR="${OUTPUT_DIR:-$OUTPUT_ROOT/JiT-L16-siam-plus-mask}"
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
    --selfflow_mask_ratio 0.25 \
    --selfflow_lambda_rep 0.5 \
    --selfflow_siam_gap \
    --use_cross_timestep \
    --cross_timestep_align_layer 4 \
    --cross_timestep_align_layer_teacher 18 \
    --cross_timestep_lambda_var 1.0 \
    --cross_timestep_var_gamma 1.0 \
    --cross_timestep_conv_proj \
    --cross_timestep_spatial_norm \
    --gen_bsz 2048 --num_images 50000 \
    --cfg 2.4 --interval_min 0.1 --interval_max 1.0 \
    --output_dir "${OUTPUT_DIR}" --resume "${OUTPUT_DIR}" \
    --data_path "${IMAGENET_PATH}" --online_eval \
    --wandb_project "${WANDB_PROJECT}" \
    --wandb_run_name JiT-L16-siam-plus-mask
