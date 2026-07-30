#!/bin/bash
# Self-Flow FAITHFUL REPRODUCTION on pixel-space JiT-L/16 — EMA teacher (paper-exact).
#
# Self-Flow (Chefer et al., BFL 2026) = Dual-Timestep Scheduling (paper §3.3) +
# cross-view representation alignment L_rep (§3.4). This launcher runs BOTH, i.e.
# the full method, as a COMPETING BASELINE against SiamFlow (xts-4to18-irepa = 2.13).
#
# The paper's numbers are latent-space SiT-XL/2 (ImageNet-256 FID: vanilla 8.3,
# SRA 7.27, REPA 5.89, Self-Flow 5.70). This is the first pixel-space JiT port, so
# the question it answers is: does Self-Flow's intra-image masking mechanism beat
# our whole-image two-view alignment when both run encoder-free on the SAME backbone?
#
# TEACHER CHOICE — the one deliberate deviation, and why there are two launchers.
# The paper uses an EMA teacher (§A.3, decay 0.9999). On JiT-L/16 we measured the
# opposite ordering: stop-grad 2.18 vs EMA 2.51, with EMA trailing even the
# unaligned 2.46 baseline. Running ONLY the paper's EMA choice would hand Self-Flow
# a configuration we already know is bad on this backbone, so we run both and report
# the better one as Self-Flow's score. This launcher = stop-grad (our finding);
# train_single_selfflow_full_L_sg.sh = stop-grad (our JiT-L/16 finding).
#
# MATCHED to the SiamFlow run everywhere else: same backbone, same 600ep/bs128/
# blr5e-5 recipe, same cfg2.4 heun/50 eval, same alignment head (conv-proj +
# spatial-norm), same layer pair 4->18. The ONLY differences are the two-view
# construction (dual-timestep per-token masking vs whole-image independent noise)
# and gamma (0.8, the paper's value) in place of lambda_ssl.
#
# --use_cross_timestep here supplies the shared alignment HEAD and its layer pair;
# --selfflow_lambda_rep > 0 routes the forward to _forward_selfflow_rep, NOT to the
# SiamFlow xts forward. R_M=0.25 is the paper's image-domain masking ratio (§A.3).
set -e
set -x

source "$(dirname "${BASH_SOURCE[0]}")/../common.sh"

OUTPUT_DIR="${OUTPUT_DIR:-$OUTPUT_ROOT/JiT-L16-selfflow-full-ema}"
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
    --grad_checkpointing \
    --use_selfflow \
    --selfflow_mask_ratio 0.25 \
    --selfflow_lambda_rep 0.8 \
    --use_cross_timestep \
    --cross_timestep_align_layer 4 \
    --cross_timestep_align_layer_teacher 18 \
    --cross_timestep_lambda_var 1.0 \
    --cross_timestep_var_gamma 1.0 \
    --cross_timestep_use_ema_teacher \
    --cross_timestep_ema_decay 0.9999 \
    --cross_timestep_conv_proj \
    --cross_timestep_spatial_norm \
    --gen_bsz 2048 --num_images 50000 \
    --cfg 2.4 --interval_min 0.1 --interval_max 1.0 \
    --output_dir "${OUTPUT_DIR}" --resume "${OUTPUT_DIR}" \
    --data_path "${IMAGENET_PATH}" --online_eval \
    --wandb_project "${WANDB_PROJECT}" \
    --wandb_run_name JiT-L16-selfflow-full-ema
