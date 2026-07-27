#!/bin/bash
# Run the iREPA-head layer sweep locally, one full run after another.
#
# Each pair is a FRESH full-600ep run using the best config (xts + iREPA conv-proj +
# spatial-norm, JiT-L/16 — the 4to18-irepa headline), differing ONLY in the
# student->teacher align layer. One 8-GPU node per run, sequentially.
#
# Usage:
#   bash scripts/xts/run_irepa_layer_sweep.sh                       # the default pairs
#   PAIRS="4-4 4-8 4-12 4-16 4-20" bash scripts/xts/run_irepa_layer_sweep.sh
#   DRY_RUN=1 bash scripts/xts/run_irepa_layer_sweep.sh             # print, don't run
#
# Config source of truth: scripts/xts/train_single_xts_L_irepa_sweep.sh (reads LS/LT),
# byte-identical to train_single_xts_L_4to18_irepa.sh except align layers / run name /
# output dir. Each run gets its OWN output dir (JiT-L16-xts-<LS>to<LT>-irepa), and
# --resume only recovers an interrupted run of the same pair, so pairs never collide.
#
# On a scheduler, submit these as separate jobs instead of looping here — each pair is
# an independent ~600-epoch run.
set -e

cd "$(dirname "$0")/../.."   # repo root
source scripts/common.sh

# Full cross through the 4->18 anchor (not rerun), all on the final iREPA setup:
#   teacher axis @ student=4 : 4->4 (same-layer control), 4->12, [4->18 anchor], 4->24
#   student axis @ teacher=18: 2, 4 (anchor), 6, 8, 12
# Both axes swept in full — the point is to map the layer geometry on THIS head, not to
# trust the earlier MLP-core-only sweep. 4->24 is the deepest-teacher endpoint (last
# block, near the velocity output).
PAIRS=${PAIRS:-"4-4 4-12 4-24 2-18 6-18 8-18 12-18"}
DRY_RUN=${DRY_RUN:-0}

echo "iREPA-head layer sweep (best xts + iREPA + L/16 config)"
echo "  pairs : $PAIRS"
echo "  each  : FRESH full-600ep run on ${NPROC_PER_NODE} GPU(s)"
echo "  mode  : $([ "$DRY_RUN" = 1 ] && echo 'DRY_RUN (print only)' || echo 'RUN sequentially')"
echo ""

for pair in $PAIRS; do
  LS=${pair%-*}; LT=${pair#*-}
  cmd="env LS=${LS} LT=${LT} bash scripts/xts/train_single_xts_L_irepa_sweep.sh"
  echo ">>> ${LS}->${LT}   $cmd"
  if [ "$DRY_RUN" = 1 ]; then
    echo "    (dry-run: not executed)"
  else
    eval "$cmd"
  fi
done

echo ""
if [ "$DRY_RUN" = 1 ]; then
  echo "DRY_RUN done. Re-run WITHOUT DRY_RUN=1 to actually train."
else
  echo "All pairs done. Output dirs: \$OUTPUT_ROOT/JiT-L16-xts-<pair>-irepa/"
fi
