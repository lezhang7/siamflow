#!/usr/bin/env bash
# SECONDARY / APPENDIX — spatial sufficiency at the attention level: full-method patch
# attention should be MORE spatially structured / noise-invariant than the no-align
# baseline (ACR + dispersion-vs-layer). EVAL-ONLY: no training, no 50k sampling.
#
# This is appendix-only, and a NULL result is LIKELY and ON-THESIS: the alignment loss
# never touches attention directly. Report honestly per the CONFIRM/REFUTE criteria in
# eval_attn_viz.py's docstring; on a null, omit the figure rather than re-rolling.
#
# Runs eval_attn_viz.py with mode=both (ACR qualitative + dispersion/entropy metric)
# comparing FULL vs BASELINE. Loads EMA-1 backbone (net.*) weights only, strict=False,
# so the baseline (which lacks the off-path conv projector head) loads cleanly against
# the same Denoiser backbone. The SAME model-construction args are passed for BOTH
# checkpoints because the eval builds ONE Denoiser(args) backbone and loads only net.*
# into it; the FULL flags are a strict superset for the backbone (conv_proj /
# spatial_norm only affect the off-path cross_ts_head, which is not part of net).
#
# Usage:
#   CKPT_BASELINE=... CKPT_FULL=... DATA_PATH=/data/imagenet \
#     bash scripts/analysis/run_attn_viz.sh
set -euo pipefail
set -x

source "$(dirname "${BASH_SOURCE[0]}")/../common.sh"
source "$(dirname "${BASH_SOURCE[0]}")/ckpts.sh"

require_ckpt CKPT_BASELINE
require_ckpt CKPT_FULL
require_val_split
ensure_matplotlib

OUTDIR="${OUTDIR:-$OUTPUT_ROOT/analysis_attn-viz}"
mkdir -p "$OUTDIR"

python3 eval_attn_viz.py \
    --model JiT-L/16 \
    --img_size 256 --noise_scale 1.0 \
    --P_mean -0.8 --P_std 0.8 \
    --use_cross_timestep \
    --cross_timestep_align_layer 4 \
    --cross_timestep_align_layer_teacher 18 \
    --cross_timestep_conv_proj \
    --cross_timestep_spatial_norm \
    --data_path "$DATA_PATH" \
    --ckpt          "$CKPT_FULL" \
    --baseline_ckpt "$CKPT_BASELINE" \
    --mode both --block 18 --teacher_t 0.75 \
    --num_acr_images 6 --num_metric_images 512 --metric_batch 16 \
    --head_agg mean --query_rule maxnorm --seed 0 \
    --output        "$OUTDIR/attn_acr.png" \
    --metric_output "$OUTDIR/attn_dispersion.png" \
    --metric_csv    "$OUTDIR/attn_metric.csv"

echo
echo "DONE (SECONDARY / appendix). Outputs in $OUTDIR:"
echo "  attn_acr.png         ACR figure: baseline vs FULL, eps1/eps2/|diff|, shared color scale"
echo "  attn_dispersion.png  dispersion + entropy vs layer (two curves, std bands)"
echo "  attn_metric.csv      per-layer mean/std for both models + patch->class mass control"
echo
echo "READ per eval_attn_viz.py CONFIRM (C1-C5): the appendix figure holds ONLY if the FULL"
echo "dispersion is CONSISTENTLY LOWER than baseline over the metric images, negligible at"
echo "blocks 1-3 and present from block 4 on (onset-at-4), with non-overlapping +/-std, and the"
echo "ACR |diff| maps visibly smaller for FULL. Otherwise -> NULL: OMIT the figure"
echo "(a null is on-thesis: the alignment loss never touches attention). Do not re-roll."
