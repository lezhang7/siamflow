# Checkpoint resolution for the SiamFlow analyses. Sourced, not executed.
#
# All six analyses compare the same three models, which differ only in the
# auxiliary alignment head:
#
#   CKPT_BASELINE   JiT-L/16, no alignment                          (control)
#   CKPT_CORE       + cross-timestep align 4->18, MLP projector     (core)
#   CKPT_FULL       + iREPA conv-projector and spatial-norm         (full)
#
# Point each at a local checkpoint-*.pth before running an analysis, e.g.
#
#   CKPT_BASELINE=$OUTPUT_ROOT/JiT-L16-baseline-ctrl/checkpoint-last.pth \
#   CKPT_CORE=$OUTPUT_ROOT/JiT-L16-xts-asym-4to18/checkpoint-last.pth \
#   CKPT_FULL=$OUTPUT_ROOT/JiT-L16-xts-4to18-irepa/checkpoint-last.pth \
#     bash scripts/analysis/run_freq_band.sh
#
# The matching training launchers are:
#   baseline  scripts/baseline/train_single_baseline_L_ctrl.sh
#   core      scripts/xts/train_single_xts_L_4to18.sh
#   full      scripts/xts/train_single_xts_L_4to18_irepa.sh

# require_ckpt <VAR_NAME> [optional]
# Fails with an actionable message if the variable is unset or the file is missing.
# Pass "optional" to allow an empty value (the caller then skips that model).
require_ckpt() {
    local var="$1" opt="${2:-}"
    local val="${!var:-}"
    if [[ -z "$val" ]]; then
        if [[ "$opt" == "optional" ]]; then
            return 0
        fi
        echo "ERROR: \$$var is not set." >&2
        echo "       Set it to a local checkpoint-*.pth; see scripts/analysis/ckpts.sh." >&2
        exit 1
    fi
    if [[ ! -f "$val" ]]; then
        echo "ERROR: \$$var=$val does not exist." >&2
        exit 1
    fi
}

# require_val_split -- the probe and the feature visualizations read $DATA_PATH/val
# with no fallback. Build it if absent.
require_val_split() {
    local val_dir="$DATA_PATH/val"
    local n=0
    if [[ -d "$val_dir" ]]; then
        # `head` closes the pipe once it has enough lines, which SIGPIPEs `find`. Under
        # the callers' `set -o pipefail` that would abort the whole analysis -- and only
        # in the healthy case, where val actually holds more than 40k images. Count in a
        # subshell with pipefail off.
        n=$(set +o pipefail; find "$val_dir" -name '*.JPEG' 2>/dev/null | head -40000 | wc -l)
    fi
    if [[ "$n" -lt 40000 ]]; then
        echo "== $val_dir has $n images; building it via scripts/data/prepare_imagenet_val.sh =="
        bash "$(dirname "${BASH_SOURCE[0]}")/../data/prepare_imagenet_val.sh"
    fi
}

# ensure_matplotlib -- the plotting paths import it lazily, so a missing install
# only surfaces after the expensive forward passes. Check up front.
ensure_matplotlib() {
    python3 -c "import matplotlib" 2>/dev/null || pip install -q matplotlib
}
