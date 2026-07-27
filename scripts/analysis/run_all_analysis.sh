#!/usr/bin/env bash
# Run every SiamFlow analysis in one shot, in interpretive priority order.
# All six are EVAL-ONLY (no training, no 50k sampling) and share the same three
# checkpoints; see scripts/analysis/ckpts.sh for how to point at them.
#
# Usage:
#   CKPT_BASELINE=... CKPT_CORE=... CKPT_FULL=... DATA_PATH=/data/imagenet \
#     bash scripts/analysis/run_all_analysis.sh
#
#   # or a subset, by name:
#   CKPT_... bash scripts/analysis/run_all_analysis.sh freq_band probe
#
# Each analysis is independent; a failure is logged and the rest still run.
set -uo pipefail

HERE="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
cd "$HERE/../.."   # repo root — the eval scripts expect to run from there

# Default order: marquee frequency band first, appendix attention last.
ANALYSES=(freq_band probe ode_geom spatial_viz pca_grid attn_viz)
if [[ $# -gt 0 ]]; then
  ANALYSES=("$@")
fi

ok=(); fail=()
for a in "${ANALYSES[@]}"; do
  script="scripts/analysis/run_${a}.sh"
  if [[ ! -f "$script" ]]; then
    echo "!! SKIP (no such analysis): $a  ->  $script"
    fail+=("$a"); continue
  fi
  echo "==================================================================="
  echo "==> $script"
  echo "==================================================================="
  if bash "$script"; then ok+=("$a"); else fail+=("$a"); fi
  echo
done

echo "======================== summary ========================"
echo "succeeded (${#ok[@]}):"
for a in "${ok[@]:-}";   do [[ -n "$a" ]] && echo "   $a"; done
echo "failed    (${#fail[@]}):"
for a in "${fail[@]:-}"; do [[ -n "$a" ]] && echo "   $a"; done

[[ ${#fail[@]} -eq 0 ]]
