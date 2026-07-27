#!/usr/bin/env bash
# One-click frequency-domain mechanism test for SiamFlow.
# Runs eval_freq_analysis.py mode A for each checkpoint, then mode B to plot WHERE
# in (timestep t, spatial frequency) the SSL gain lives. EVAL-ONLY (no training,
# no sampling). Prediction: SiamFlow reduces xhat0 denoising error in a MID band,
# concentrated at high noise (small t).
#
# Provide checkpoints + ImageNet path via env vars (all overridable):
#   CKPT_SIAM  full method  (JiT-L16-xts-4to18-irepa)   [required]
#   CKPT_BASE  baseline     (JiT-L16-baseline)          [required]
#   CKPT_CORE  MLP core     (JiT-L16-xts-asym-4to18)    [optional, ""=skip]
#   DATA_PATH  ImageNet dir with a val/ subdir          [required]
#   OUTDIR     where npz + png land                     [default ./freq_out]
#   NUM_IMAGES / NUM_NOISE / T_GRID / BATCH             [have defaults]
#
# Example:
#   CKPT_SIAM=./output/JiT-L16-xts-4to18-irepa/checkpoint-last.pth \
#   CKPT_BASE=./output/JiT-L16-baseline-ctrl/checkpoint-last.pth \
#   CKPT_CORE=./output/JiT-L16-xts-asym-4to18/checkpoint-last.pth \
#   DATA_PATH=/data/imagenet bash scripts/analysis/eval_freq_analysis.sh
set -euo pipefail

CKPT_SIAM="${CKPT_SIAM:?set CKPT_SIAM to the xts-4to18-irepa checkpoint-*.pth}"
CKPT_BASE="${CKPT_BASE:?set CKPT_BASE to the baseline checkpoint-*.pth}"
CKPT_CORE="${CKPT_CORE:-}"
DATA_PATH="${DATA_PATH:?set DATA_PATH to an ImageNet dir with a val/ subdir}"
OUTDIR="${OUTDIR:-./freq_out}"
NUM_IMAGES="${NUM_IMAGES:-256}"
NUM_NOISE="${NUM_NOISE:-2}"
T_GRID="${T_GRID:-0.05,0.1,0.15,0.2,0.3,0.4,0.5,0.6,0.7,0.8,0.9}"
BATCH="${BATCH:-32}"

mkdir -p "$OUTDIR"
COMMON=(--model JiT-L/16 --img_size 256 --noise_scale 1.0 \
        --data_path "$DATA_PATH" --num_images "$NUM_IMAGES" --num_noise "$NUM_NOISE" \
        --t_grid "$T_GRID" --batch_size "$BATCH")

echo "== [1/N] baseline =="
python3 eval_freq_analysis.py "${COMMON[@]}" --ckpt "$CKPT_BASE" \
    --label baseline --out_npz "$OUTDIR/freq_baseline.npz"

echo "== [2/N] SiamFlow (full) =="
python3 eval_freq_analysis.py "${COMMON[@]}" --ckpt "$CKPT_SIAM" \
    --label SiamFlow --out_npz "$OUTDIR/freq_siamflow.npz"

NPZS=("$OUTDIR/freq_baseline.npz" "$OUTDIR/freq_siamflow.npz")
LABELS=(baseline SiamFlow)

if [[ -n "$CKPT_CORE" ]]; then
  echo "== [3/N] MLP core (no spatial projector) =="
  python3 eval_freq_analysis.py "${COMMON[@]}" --ckpt "$CKPT_CORE" \
      --label MLPcore --out_npz "$OUTDIR/freq_core.npz"
  NPZS+=("$OUTDIR/freq_core.npz")
  LABELS+=(MLPcore)
fi

echo "== compare + plot =="
python3 eval_freq_analysis.py --compare "${NPZS[@]}" --labels "${LABELS[@]}" \
    --output "$OUTDIR/freq_analysis.png"

echo
echo "DONE. Outputs in $OUTDIR/:"
echo "  freq_analysis.png       (t x freq) relative-error-reduction heatmap + gain-vs-t by band"
echo "  freq_analysis_cuts.png  error-spectrum line cuts at t=0.2/0.5/0.8"
echo "  freq_*.npz              raw (t x freq) error spectra per model"
echo
echo "READ: expect the SiamFlow-vs-baseline heatmap to be RED (error reduced) in a MID"
echo "freq band (~0.1-0.3 cyc/px), strongest at SMALL t (high noise). If the gain sits at"
echo "DC/low or spreads flat across all freq, the frequency-band hypothesis is NOT supported."
