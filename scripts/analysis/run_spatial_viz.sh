#!/usr/bin/env bash
# SiamFlow — spatial sufficiency. EVAL-ONLY (no training, no 50k gen).
#
# Claim under test: the active ingredient of the alignment is SPATIAL STRUCTURE. The
# block-18 patch-token features the head aligns to should form a spatially coherent
# PCA feature map (object layout visible on the GxG token grid), and a token SHUFFLE
# should DESTROY that map. This is the eval-only proxy for the (retrain)
# --cross_timestep_shuffle_tokens FID control.
#   CONFIRM = coherent map for FULL, destroyed by the shuffle panel; baseline markedly
#             less coherent at the same block.
#   REFUTE  = no coherent structure, or the map is shuffle-invariant.
#
# Usage:
#   CKPT_BASELINE=... CKPT_FULL=... DATA_PATH=/data/imagenet \
#     bash scripts/analysis/run_spatial_viz.sh
set -euo pipefail
set -x

source "$(dirname "${BASH_SOURCE[0]}")/../common.sh"
source "$(dirname "${BASH_SOURCE[0]}")/ckpts.sh"

require_ckpt CKPT_BASELINE
require_ckpt CKPT_FULL
require_val_split
ensure_matplotlib

OUTDIR="${OUTDIR:-$OUTPUT_ROOT/analysis_spatial-shuffle}"
mkdir -p "$OUTDIR"

# Shared visualization args (block 18 = teacher align layer; EMA weights by default).
COMMON=(--data_path "$DATA_PATH" --img_size 256 --noise_scale 1.0 \
        --P_mean -0.8 --P_std 0.8 \
        --num_viz_images 8 --teacher_t 0.75 --block 18 --seed 0)

echo "== [1/2] FULL: xts-4to18 + iREPA (conv-proj + spatial-norm) =="
python3 eval_spatial_viz.py \
    --model JiT-L/16 \
    --use_cross_timestep \
    --cross_timestep_align_layer 4 \
    --cross_timestep_align_layer_teacher 18 \
    --cross_timestep_conv_proj \
    --cross_timestep_spatial_norm \
    --ckpt "$CKPT_FULL" \
    --output "$OUTDIR/spatial_viz_full.png" \
    "${COMMON[@]}"

echo "== [2/2] BASELINE (no SSL) contrast =="
python3 eval_spatial_viz.py \
    --model JiT-L/16 \
    --ckpt "$CKPT_BASELINE" \
    --output "$OUTDIR/spatial_viz_baseline.png" \
    "${COMMON[@]}"

echo
echo "DONE. Outputs in $OUTDIR/:"
echo "  spatial_viz_full.png      [input | block-18 PCA features | tokens-shuffled] for FULL"
echo "  spatial_viz_baseline.png  same panels for the no-SSL baseline (contrast)"
echo
echo "READ: CONFIRM if the FULL model's block-18 feature map is spatially coherent (object"
echo "layout tracks the input) AND the tokens-shuffled panel destroys that layout. The baseline"
echo "should be markedly LESS coherent at the same block. REFUTE if FULL shows no coherent"
echo "structure or the shuffle leaves the map unchanged."
