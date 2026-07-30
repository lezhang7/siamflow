# Shared environment for every SiamFlow launcher. Sourced, not executed.
#
# Nothing here is cluster-specific: the launchers under scripts/ run unchanged on
# a workstation, a SLURM allocation, or any 8-GPU box, as long as `torchrun` and
# `python` are already on PATH (activate your conda/venv before calling them).
#
# Launchers must be invoked FROM THE REPOSITORY ROOT -- they reference main_jit.py,
# the eval_*.py scripts, and sibling launchers by relative path. The guard at the
# bottom of this file fails fast rather than letting a run write to the wrong place.
#
# Override any of these in the environment before invoking a launcher:
#
#   DATA_PATH       ImageNet root holding train/ and val/     default ./data/imagenet
#   OUTPUT_ROOT     parent dir for per-run output dirs        default ./output
#   NPROC_PER_NODE  GPUs per node                             default 8
#   NNODES          number of nodes (multi-node launchers)    default 1
#   NODE_RANK       this node's rank in [0, NNODES)           default 0
#   MASTER_ADDR     rendezvous host                           default 127.0.0.1
#   MASTER_PORT     rendezvous port                           default 29500
#   WANDB_PROJECT   set non-empty to enable wandb logging     default "" (disabled)
#   EPOCHS          override a launcher's epoch count; handy
#                   for a short smoke test before a full run   default per-launcher
#   HF_CACHE_DIR    HuggingFace download cache for the val
#                   split (~6 GB); only read by
#                   scripts/data/prepare_imagenet_val.sh      default under $HF_HOME
#
# Example:
#   DATA_PATH=/data/imagenet OUTPUT_ROOT=/scratch/siamflow \
#     bash scripts/xts/train_single_xts_L_4to18_irepa.sh

export DATA_PATH="${DATA_PATH:-./data/imagenet}"
export OUTPUT_ROOT="${OUTPUT_ROOT:-./output}"
export NPROC_PER_NODE="${NPROC_PER_NODE:-8}"

export NNODES="${NNODES:-1}"
export NODE_RANK="${NODE_RANK:-0}"
export MASTER_ADDR="${MASTER_ADDR:-127.0.0.1}"
export MASTER_PORT="${MASTER_PORT:-29500}"

# Empty project => main_jit.py skips wandb init entirely (see main_jit.py).
export WANDB_PROJECT="${WANDB_PROJECT:-}"

# Rendezvous can be slow to form on large multi-node jobs; the torch default of
# 300s is not always enough.
export TORCH_DIST_INIT_BARRIER_TIMEOUT="${TORCH_DIST_INIT_BARRIER_TIMEOUT:-1800}"

# Fail fast on the one invocation mistake that would otherwise fail confusingly
# (or, worse, silently write to the wrong directory).
if [[ ! -f main_jit.py ]]; then
    echo "ERROR: launchers must be run from the repository root." >&2
    echo "       cwd is $(pwd), which has no main_jit.py." >&2
    echo "       Try:  cd <repo> && bash scripts/<group>/<launcher>.sh" >&2
    exit 1
fi

mkdir -p "$OUTPUT_ROOT"
