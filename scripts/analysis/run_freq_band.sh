#!/usr/bin/env bash
# SiamFlow — the frequency "teaching band". EVAL-ONLY (no training,
# no 50k sampling).
#
# Claim under test: the cross-timestep alignment lowers the model's per-frequency
# denoising error of xhat0 = F_theta(z_t, t, y) specifically in a MID spatial-frequency
# band (~0.1-0.3 cyc/px), with a LARGER reduction at high noise (small t), and each
# model's per-t error cutoff moving to lower frequency as t decreases (Wiener).
# This is the marquee eval that upgrades the frequency account from hypothesis to
# own-evidence.
#
# All three checkpoints share the same JiT-L/16 backbone; the eval loads with
# strict=False and reads only net.* + EMA-1 weights, so no per-checkpoint build
# flags are needed (the driver passes --model JiT-L/16 for all three).
#
# Usage:
#   CKPT_BASELINE=... CKPT_FULL=... [CKPT_CORE=...] DATA_PATH=/data/imagenet \
#     bash scripts/analysis/run_freq_band.sh
set -euo pipefail
set -x

source "$(dirname "${BASH_SOURCE[0]}")/../common.sh"
source "$(dirname "${BASH_SOURCE[0]}")/ckpts.sh"

require_ckpt CKPT_BASELINE
require_ckpt CKPT_FULL
require_ckpt CKPT_CORE optional
ensure_matplotlib

OUTDIR="${OUTDIR:-$OUTPUT_ROOT/analysis_freq-band}"
mkdir -p "$OUTDIR"

# --- hand off to the driver, which does the per-model mode-A runs + mode-B compare ---
export CKPT_BASE="$CKPT_BASELINE"
export CKPT_SIAM="$CKPT_FULL"
export CKPT_CORE="${CKPT_CORE:-}"
export DATA_PATH OUTDIR
# defaults inside eval_freq_analysis.sh: NUM_IMAGES=256 NUM_NOISE=2 BATCH=32
#   T_GRID=0.05,0.1,0.15,0.2,0.3,0.4,0.5,0.6,0.7,0.8,0.9
bash "$(dirname "${BASH_SOURCE[0]}")/eval_freq_analysis.sh"

echo
echo "DONE. Outputs in $OUTDIR:"
echo "  freq_analysis.png / freq_analysis_cuts.png"
echo "  freq_baseline.npz / freq_siamflow.npz / freq_core.npz"
echo
echo "READ: expect the SiamFlow-vs-baseline heatmap to be RED (error reduced) in a MID"
echo "freq band (~0.1-0.3 cyc/px), strongest at SMALL t (high noise). If the gain sits at"
echo "DC/low or spreads flat across all freq, the frequency-band hypothesis is NOT supported."
