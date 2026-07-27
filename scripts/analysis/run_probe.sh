#!/usr/bin/env bash
# SiamFlow theory confirmation — linear-probe sweep over
# (align_layer x eval_t) for baseline / core / full. EVAL-ONLY: no training,
# no 50k generation.
#
# Theory: the FM optimum is the posterior mean, so the
# align-layer features are a CONTENT sufficient statistic; a CLEANER view is strictly
# more informative (probe top-1 should RISE with eval_t toward 1.0); and the
# Rao-Blackwellized content target should make the aligned student block-4 (and the
# teacher block-18) MORE content-predictive than baseline. Report RELATIVE to the
# matched baseline at each (layer, t) cell.
#
# CAVEAT: shared-trunk cross-timestep cosine hit a ~9.66% probe ceiling on B/16. A
# flat / at-ceiling result is a plausible NEGATIVE that reframes "representations
# improve" as "the FID gain is pure regularization". That is itself reportable.
#
# Runs on a single 8-GPU node. Needs $DATA_PATH/val (built automatically if absent).
#
# Usage:
#   CKPT_BASELINE=... CKPT_CORE=... CKPT_FULL=... DATA_PATH=/data/imagenet \
#     bash scripts/analysis/run_probe.sh
set -euo pipefail
set -x

source "$(dirname "${BASH_SOURCE[0]}")/../common.sh"
source "$(dirname "${BASH_SOURCE[0]}")/ckpts.sh"

require_ckpt CKPT_BASELINE
require_ckpt CKPT_CORE
require_ckpt CKPT_FULL
require_val_split

OUTDIR="${OUTDIR:-$OUTPUT_ROOT/analysis_probe-layer-t}"
mkdir -p "$OUTDIR"

# Sweep grids.
ALIGN_LAYERS=(4 8 12 18)
EVAL_TS=(0.2 0.5 0.8 1.0)

# Per-checkpoint MODEL-CONSTRUCTION flags: they must match training so the Denoiser
# instantiates the SAME submodules -> strict state_dict load. All three share
# --model JiT-L/16 --img_size 256 --noise_scale 1.0 --P_mean -0.8 --P_std 0.8.
# NOTE: eval_linear_probe.py DEFAULTS --use_cross_timestep TRUE, so the baseline
# (no xts) MUST pass --no_cross_timestep or the strict load fails.
COMMON=(--model JiT-L/16 --img_size 256 --noise_scale 1.0 --P_mean -0.8 --P_std 0.8 \
        --class_num 1000 --data_path "$DATA_PATH")

BASELINE_FLAGS=(--no_cross_timestep)
CORE_FLAGS=(--use_cross_timestep --cross_timestep_align_layer 4 \
            --cross_timestep_align_layer_teacher 18)
FULL_FLAGS=(--use_cross_timestep --cross_timestep_align_layer 4 \
            --cross_timestep_align_layer_teacher 18 \
            --cross_timestep_conv_proj --cross_timestep_spatial_norm)

run_probe () {
  # $1 = tag (baseline|core|full), $2 = ckpt path, rest = model flags
  local tag="$1"; shift
  local ckpt="$1"; shift
  local -a model_flags=("$@")
  for L in "${ALIGN_LAYERS[@]}"; do
    for T in "${EVAL_TS[@]}"; do
      local out="$OUTDIR/probe_${tag}_L${L}_t${T}.json"
      if [[ -f "$out" ]]; then
        echo "== SKIP (exists): $out =="
        continue
      fi
      echo "== PROBE tag=$tag align_layer=$L eval_t=$T =="
      torchrun --standalone --nproc_per_node="${NPROC_PER_NODE}" eval_linear_probe.py \
        "${COMMON[@]}" "${model_flags[@]}" \
        --checkpoint "$ckpt" \
        --align_layer "$L" --eval_t "$T" \
        --output "$out"
    done
  done
}

run_probe baseline "$CKPT_BASELINE" "${BASELINE_FLAGS[@]}"
run_probe core     "$CKPT_CORE"     "${CORE_FLAGS[@]}"
run_probe full     "$CKPT_FULL"     "${FULL_FLAGS[@]}"

# --- collect all per-cell json into one summary csv + json under OUTDIR ---
python3 - "$OUTDIR" <<'PY'
import csv, json, os, sys, glob
outdir = sys.argv[1]
rows = []
for fp in sorted(glob.glob(os.path.join(outdir, "probe_*.json"))):
    with open(fp) as f:
        r = json.load(f)
    name = os.path.basename(fp)[len("probe_"):-len(".json")]  # tag_Lx_ty
    tag = name.split("_L")[0]
    rows.append({
        "tag": tag,
        "align_layer": r.get("align_layer"),
        "eval_t": r.get("eval_t"),
        "best_top1": r.get("best_top1"),
        "best_top5": r.get("best_top5"),
        "final_top1": r.get("final_top1"),
        "final_top5": r.get("final_top5"),
        "checkpoint": r.get("checkpoint"),
        "file": name,
    })
csv_path = os.path.join(outdir, "probe_sweep_summary.csv")
with open(csv_path, "w", newline="") as f:
    w = csv.DictWriter(f, fieldnames=["tag","align_layer","eval_t",
        "best_top1","best_top5","final_top1","final_top5","checkpoint","file"])
    w.writeheader()
    for row in sorted(rows, key=lambda x: (str(x["tag"]), x["align_layer"] or 0, x["eval_t"] or 0)):
        w.writerow(row)
with open(os.path.join(outdir, "probe_sweep_summary.json"), "w") as f:
    json.dump(rows, f, indent=2)
print(f"[collect] wrote {csv_path} ({len(rows)} cells)")
PY

echo
echo "DONE. Outputs in $OUTDIR/:"
echo "  probe_<tag>_L<layer>_t<t>.json   per-cell probe result (top1/top5 + history)"
echo "  probe_sweep_summary.csv          all cells collected (tag x layer x t)"
echo "  probe_sweep_summary.json         same, json"
echo
echo "READ: THEORY confirmed if (a) best_top1 RISES monotonically with eval_t toward 1.0"
echo "(cleaner view strictly more informative), AND (b) core/full block-4 (and block-18)"
echo "top1 > matched baseline at the SAME (layer,t) cell. A FLAT / at-ceiling result"
echo "(~<10% top1, no baseline gap) is a NEGATIVE that reframes the SSL gain as pure"
echo "FID regularization (B/16 shared-trunk probe ceiling was ~9.66%)."
