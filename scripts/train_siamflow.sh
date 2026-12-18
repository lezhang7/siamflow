#!/usr/bin/env bash
set -euo pipefail
ROOT="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")/.." && pwd)"
cd "$ROOT"
: "${IMAGENET_PATH:?Set IMAGENET_PATH to the root containing train/<class>/*.JPEG}"
export OMP_NUM_THREADS="${OMP_NUM_THREADS:-8}"
export PYTORCH_CUDA_ALLOC_CONF="${PYTORCH_CUDA_ALLOC_CONF:-expandable_segments:True}"
if [[ -n "${OUTPUT_DIR:-}" ]]; then
  set -- --output-dir "$OUTPUT_DIR" "$@"
fi
exec torchrun --standalone --nproc_per_node="${GPUS:-8}" train.py \
  --method siamflow --data-path "$IMAGENET_PATH" \
  --batch-size "${BATCH_SIZE:-128}" --epochs 600 --warmup-epochs 5 \
  --blr 5e-5 "$@"
