#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "${BASH_SOURCE[0]}")/.."
if [[ $# -ne 1 ]]; then
  echo "Usage: bash scripts/evaluate.sh CHECKPOINT" >&2
  exit 2
fi
checkpoint="$1"
[[ -f "$checkpoint" ]] || { echo "Checkpoint not found: $checkpoint" >&2; exit 2; }
output_dir="${OUTPUT_DIR:-$(dirname "$checkpoint")/evaluation}"
batch_size="${BATCH_SIZE:-64}"
reference="${FID_STATISTICS_FILE:-fid_stats/jit_in256_stats.npz}"
if [[ ! -f "$reference" ]]; then
  if [[ -n "${FID_STATISTICS_FILE:-}" ]]; then
    echo "Reference statistics not found: $reference" >&2
    exit 2
  fi
  mkdir -p "$(dirname "$reference")"
  temporary="$(mktemp "${reference}.XXXXXX")"
  trap 'rm -f "$temporary"' EXIT
  curl --fail --location --retry 3 \
    'https://raw.githubusercontent.com/LTH14/JiT/cbc743a2ada5e9762697da2c83f8c4f8379e8c17/fid_stats/jit_in256_stats.npz' \
    --output "$temporary"
  mv "$temporary" "$reference"
  trap - EXIT
fi
python sample.py --checkpoint "$checkpoint" --output-dir "$output_dir/images" \
  --num-images 50000 --batch-size "$batch_size"
python evaluate.py --images "$output_dir/images" --fid-statistics-file "$reference" \
  --num-images 50000 --batch-size "$batch_size" --output "$output_dir/metrics.json"
