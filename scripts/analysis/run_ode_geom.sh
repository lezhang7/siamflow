#!/usr/bin/env bash
# SiamFlow compatibility check (ODE geometry). EVAL-ONLY (no training,
# no 50k sampling).
#
# Claim: alignment "selects among near-FM-optimal representations, it does not pull
# v_theta off F*". So the learned velocity ODE for FULL should be NO WORSE than
# BASELINE (ideally straighter / lower low-NFE self-displacement).
#   CONFIRM: full <= baseline on low-NFE D_NFE and on cfg=1.0 straightness S.
#   REFUTE:  full materially worse (the alignment distorts the velocity field).
#
# eval_ode_geometry.py does a STRICT state_dict load, so each checkpoint gets the
# model-construction flags it was trained with:
#   baseline : --model JiT-L/16                              (NO --use_cross_timestep)
#   core     : + --use_cross_timestep --cross_timestep_align_layer 4 \
#                --cross_timestep_align_layer_teacher 18
#   full     : core + --cross_timestep_conv_proj --cross_timestep_spatial_norm
# All: --img_size 256 --noise_scale 1.0 --P_mean -0.8 --P_std 0.8. EMA-1 weights are
# used inside the eval (mirrors the FID snapshot).
#
# Usage:
#   CKPT_BASELINE=... CKPT_CORE=... CKPT_FULL=... bash scripts/analysis/run_ode_geom.sh
set -euo pipefail
set -x

source "$(dirname "${BASH_SOURCE[0]}")/../common.sh"
source "$(dirname "${BASH_SOURCE[0]}")/ckpts.sh"

require_ckpt CKPT_BASELINE
require_ckpt CKPT_CORE
require_ckpt CKPT_FULL

OUTDIR="${OUTDIR:-$OUTPUT_ROOT/analysis_ode-geometry}"
mkdir -p "$OUTDIR"

# eval_ode_geometry.py takes --resume as a DIRECTORY and appends
# 'checkpoint-last.pth', so stage each checkpoint under that name in its own dir.
STAGE="${STAGE_DIR:-$OUTDIR/ckpt_stage}"
stage_ckpt () {  # stage_ckpt <tag> <src.pth> -> echoes the staged directory
  local tag="$1" src="$2"
  local dir="$STAGE/$tag"
  mkdir -p "$dir"
  local dst="$dir/checkpoint-last.pth"
  if [[ ! -e "$dst" ]]; then
    ln -s "$(cd "$(dirname "$src")" && pwd)/$(basename "$src")" "$dst" 2>/dev/null \
      || cp "$src" "$dst"
  fi
  echo "$dir"
}

DIR_BASELINE=$(stage_ckpt baseline "$CKPT_BASELINE")
DIR_CORE=$(stage_ckpt core "$CKPT_CORE")
DIR_FULL=$(stage_ckpt full "$CKPT_FULL")

COMMON=(--img_size 256 --noise_scale 1.0 --P_mean -0.8 --P_std 0.8 \
        --cfg 2.4 --interval_min 0.1 --interval_max 1.0 \
        --geom_n_images 32 --geom_n_seeds 3 --geom_nfe_list 2,4,6,8,12 --geom_ref_nfe 100)

echo "== [1/3] baseline (no SSL) =="
python3 eval_ode_geometry.py \
    --model JiT-L/16 \
    "${COMMON[@]}" \
    --resume "$DIR_BASELINE" \
    --geom_label baseline \
    --geom_out "$OUTDIR/ode_geom_baseline.json"

echo "== [2/3] core (xts 4to18, MLP projector) =="
python3 eval_ode_geometry.py \
    --model JiT-L/16 \
    --use_cross_timestep \
    --cross_timestep_align_layer 4 \
    --cross_timestep_align_layer_teacher 18 \
    "${COMMON[@]}" \
    --resume "$DIR_CORE" \
    --geom_label core \
    --geom_out "$OUTDIR/ode_geom_core.json"

echo "== [3/3] full (xts 4to18 + iREPA conv-proj + spatial-norm) =="
python3 eval_ode_geometry.py \
    --model JiT-L/16 \
    --use_cross_timestep \
    --cross_timestep_align_layer 4 \
    --cross_timestep_align_layer_teacher 18 \
    --cross_timestep_conv_proj \
    --cross_timestep_spatial_norm \
    "${COMMON[@]}" \
    --resume "$DIR_FULL" \
    --geom_label full \
    --geom_out "$OUTDIR/ode_geom_full.json"

echo
echo "DONE. Per-model geometry (json + npz) in $OUTDIR:"
ls -la "$OUTDIR"
echo
echo "READ: CONFIRM iff FULL's low-NFE self-displacement D_NFE and cfg=1.0"
echo "straightness S are <= BASELINE (alignment does not pull v_theta off F*)."
echo "REFUTE iff FULL is materially worse than BASELINE."
