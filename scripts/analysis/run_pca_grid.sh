#!/usr/bin/env bash
# SiamFlow — PCA feature-map grid across (block x timestep), baseline vs core vs full.
# EVAL-ONLY (no training, no 50k sampling). Single GPU.
#
# Tests whether the spatial regularizer sharpens HIGH-NOISE (small t) structure:
# renders PCA->RGB feature maps for each (block, t) side by side per model, plus a
# per-panel Moran's I spatial autocorrelation and a Moran-vs-t summary curve.
#
# Usage:
#   CKPT_BASELINE=... CKPT_CORE=... CKPT_FULL=... DATA_PATH=/data/imagenet \
#     bash scripts/analysis/run_pca_grid.sh
set -euo pipefail
set -x

source "$(dirname "${BASH_SOURCE[0]}")/../common.sh"
source "$(dirname "${BASH_SOURCE[0]}")/ckpts.sh"

require_ckpt CKPT_BASELINE
require_ckpt CKPT_CORE
require_ckpt CKPT_FULL
require_val_split
ensure_matplotlib

OUTDIR="${OUTDIR:-$OUTPUT_ROOT/analysis_pca-grid}"
mkdir -p "$OUTDIR"

# Model-construction flags = the FULL (SiamFlow) build, so Denoiser(args) has the
# cross_ts_head; the eval loads all three checkpoints with strict=False and reads only
# net.*, so baseline/core (which lack or differ in the head) load cleanly too.
python3 eval_pca_grid.py \
    --model JiT-L/16 --img_size 256 --noise_scale 1.0 --P_mean -0.8 --P_std 0.8 \
    --use_cross_timestep \
    --cross_timestep_align_layer 4 \
    --cross_timestep_align_layer_teacher 18 \
    --cross_timestep_conv_proj \
    --cross_timestep_spatial_norm \
    --ckpt "$CKPT_FULL" \
    --baseline_ckpt "$CKPT_BASELINE" \
    --core_ckpt "$CKPT_CORE" \
    --data_path "$DATA_PATH" \
    --blocks 4,8,12,18 \
    --t_grid 0.1,0.2,0.3,0.5,0.7,0.9 \
    --num_viz_images 4 \
    --seed 0 \
    --out_dir "$OUTDIR"

echo
echo "DONE. Outputs in $OUTDIR/:"
echo "  pca_grid_inputs.png   input thumbnails"
echo "  pca_grid_img<k>.png   per-image grid: rows=blocks, cols=(baseline|core|full)x t,"
echo "                        each panel labeled with Moran's I"
echo "  moran_vs_t.png        spatial structure (Moran's I of PC1) vs t, per block, one line per model"
echo "  moran_summary.csv     tag,block,t,morans_I"
echo
echo "READ: hypothesis supported if full's Moran's I exceeds baseline's at SMALL t (high noise)"
echo "— i.e. full builds coherent spatial structure earlier in the noise schedule than baseline."
