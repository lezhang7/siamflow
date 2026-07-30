# SiamFlow: Self-Supervised Representation Alignment for Pixel-Space Generation

Representation alignment improves diffusion and flow-matching generators, but it aligns
the generator to a **pretrained external encoder** such as DINOv2. SiamFlow removes the
encoder and performs the alignment as self-supervision *inside* the generator.

Two noise levels of one image are two views. The **same** network runs a gradient pass on
a noisier student view and a stop-gradient pass on a cleaner teacher view. A convolutional,
spatially-normalized projector with a SimSiam-style predictor carries the alignment. No
external encoder, no momentum encoder, no negatives, no added sampling cost.

On ImageNet 256×256 with JiT-L/16, SiamFlow reaches **FID 2.13**, from a 2.46 no-alignment
baseline, and within 0.02 FID of encoder-based PixelREPA-L/16 (2.11) at equal size.

This code is built on the PyTorch re-implementation of
[JiT](https://github.com/LTH14/JiT) ("Back to Basics: Let Denoising Generative Models
Denoise", Li & He 2025).

## Results

ImageNet 256×256, class-conditional, 50k samples, gFID with classifier-free guidance
(cfg 2.4, Heun, 50 steps), 600 epochs, JiT-L/16 (459M).

| Model | External encoder | gFID |
|---|---|---|
| JiT-L/16 (published) | no | 2.36 |
| JiT-L/16 (our reproduction — the baseline all rows below are matched to) | no | 2.46 |
| SRA-style self-alignment (shared noise, narrow gap) | no | 2.36 |
| PixelREPA-L/16 | **yes** | **2.11** |
| **SiamFlow-L/16** | no | **2.13** |

The gain decomposes into two parts. The encoder-free core — independent noise across a
full-range timestep gap, asymmetric block 4 → block 18, stop-gradient teacher — reaches
**2.18**. The iREPA-style spatial projector then brings it to **2.13**.

| Auxiliary head (all on the 4→18 core) | gFID | Launcher |
|---|---|---|
| per-token MLP (core) | 2.18 | `scripts/xts/train_single_xts_L_4to18.sh` |
| MLP + spatial-norm, no conv | 2.23 | `scripts/xts/train_single_xts_L_4to18_irepa_snormonly.sh` |
| 3×3 conv, no spatial-norm | 2.25 | `scripts/xts/train_single_xts_L_4to18_irepa_convonly.sh` |
| 1×1 conv + spatial-norm | 2.22 | `scripts/xts/train_single_xts_L_4to18_irepa_conv1x1.sh` |
| **3×3 conv + spatial-norm (full)** | **2.13** | `scripts/xts/train_single_xts_L_4to18_irepa.sh` |
| full head, token-shuffle control | 2.20 | `scripts/xts/train_single_xts_L_4to18_irepa_shuffle.sh` |
| full head, no predictor | 2.24 | `scripts/xts/train_single_xts_L_4to18_irepa_nopred.sh` |
| full head, no variance term | 2.15 | `scripts/xts/train_single_xts_L_4to18_irepa_var0.sh` |

The token-shuffle row is the control an external target cannot run: it scrambles the token
grid before the projector, preserving the per-token alignment correspondence and the conv's
parameter count while destroying only the 3×3 spatial neighborhoods. FID regresses 2.13 →
2.20. The conv's gain is the local spatial arrangement of the target, not added capacity.

## Installation

```bash
git clone https://github.com/lezhang7/siamflow.git
cd siamflow

conda env create -f environment.yaml
conda activate siamflow
```

Or into an existing environment with PyTorch already installed:

```bash
pip install -r requirements.txt
```

FID and Inception Score use a [customized
`torch-fidelity`](https://github.com/LTH14/torch-fidelity) (installed by both paths above)
that evaluates against a reference image folder or precomputed statistics.

If you hit `undefined symbol: iJIT_NotifyEvent` when importing `torch`:

```bash
pip uninstall torch && pip install torch==2.5.1 --index-url https://download.pytorch.org/whl/cu124
```

## Data

Point `DATA_PATH` at an ImageNet root laid out for `torchvision.ImageFolder`:

```
$DATA_PATH/
  train/<wnid>/*.JPEG      # required for training
  val/<wnid>/*.JPEG        # required only for the linear probe and the feature visualizations
```

Training needs only `train/`. To fetch and organize `val/` from HuggingFace (needs a token
whose account has accepted the [imagenet-1k
license](https://huggingface.co/datasets/imagenet-1k)):

```bash
DATA_PATH=/data/imagenet bash scripts/data/prepare_imagenet_val.sh
```

Precomputed FID reference statistics for ImageNet 256×256 and 512×512 ship in `fid_stats/`.
`prepare_ref.py` regenerates them from a reference image folder.

## Quickstart

Four commands from a clean clone to the headline run. Needs one 8-GPU node
(H100/H200 80 GB) and ImageNet.

```bash
# 1. environment
git clone https://github.com/lezhang7/siamflow.git && cd siamflow
conda env create -f environment.yaml && conda activate siamflow

# 2. point at ImageNet (must already be train/<wnid>/*.JPEG)
export DATA_PATH=/path/to/imagenet
export OUTPUT_ROOT=/scratch/siamflow          # where checkpoints and samples land

# 3. sanity check: 2 epochs, small sample count, ~20 min
EPOCHS=2 bash scripts/xts/train_single_xts_L_4to18_irepa.sh

# 4. the real run: 600 epochs, ~5 days on 8xH100
bash scripts/xts/train_single_xts_L_4to18_irepa.sh
```

Step 3 is not a separate script — the launchers read `EPOCHS` and every other knob from
the environment, so any variable in the table below can be overridden inline. Use it to
confirm the data path, the GPU count and the FID pipeline all work before committing five
days of compute.

To watch a run, set `WANDB_PROJECT`; leave it empty and wandb is skipped entirely:

```bash
WANDB_PROJECT=siamflow bash scripts/xts/train_single_xts_L_4to18_irepa.sh
```

Fewer than 8 GPUs: set `NPROC_PER_NODE`. Note that the effective batch is
`batch_size * NPROC_PER_NODE`, so the learning rate no longer matches the reported recipe
and FID will differ.

```bash
NPROC_PER_NODE=4 bash scripts/xts/train_single_xts_L_4to18_irepa.sh
```

## Training

Every launcher under `scripts/` sources `scripts/common.sh`, which reads its configuration
from the environment. Nothing is cluster-specific. Invoke launchers **from the repository
root** — they reference `main_jit.py` and the `scripts/` tree by relative path.

| Variable | Default | Meaning |
|---|---|---|
| `DATA_PATH` | `./data/imagenet` | ImageNet root with `train/` (and `val/`) |
| `OUTPUT_ROOT` | `./output` | parent dir; each run gets `$OUTPUT_ROOT/<run-name>/` |
| `NPROC_PER_NODE` | `8` | GPUs per node |
| `NNODES`, `NODE_RANK`, `MASTER_ADDR`, `MASTER_PORT` | `1`, `0`, `127.0.0.1`, `29500` | multi-node rendezvous |
| `WANDB_PROJECT` | *empty* | set non-empty to enable wandb; empty disables it entirely |
| `EPOCHS` | per-launcher (600 for the L/16 runs) | override the epoch count; use a small value for a smoke test |
| `HF_CACHE_DIR` | under `$HF_HOME` | HuggingFace download cache for the val split (~6 GB); read only by `scripts/data/prepare_imagenet_val.sh` |

The headline run — SiamFlow-L/16, FID 2.13, one 8-GPU node, 600 epochs:

```bash
DATA_PATH=/data/imagenet OUTPUT_ROOT=/scratch/siamflow \
  bash scripts/xts/train_single_xts_L_4to18_irepa.sh
```

The matched no-alignment baseline (2.46):

```bash
DATA_PATH=/data/imagenet OUTPUT_ROOT=/scratch/siamflow \
  bash scripts/baseline/train_single_baseline_L_ctrl.sh
```

Launchers resume in place: `--resume` points at the same `$OUTPUT_DIR` the run writes to,
so re-invoking one picks up from `checkpoint-last.pth`. `--online_eval` computes FID
periodically during training.

### What a run writes

```
$OUTPUT_ROOT/<run-name>/
  checkpoint-last.pth        weights + optimizer + both EMA copies; --resume reads this
  exp_log.jsonl              per-step diagnostics (rank 0)
  events.out.tfevents.*      tensorboard
  wandb_run_id.txt           stable id so a resumed run continues the same wandb run
  <method>-steps.../         50k samples for the FID pass; deleted once FID is computed
```

FID is evaluated every 40 epochs by default (`--eval_freq`), so a 600-epoch run gives 16
points. Sampling uses the first EMA copy, not the live weights.

### Checking a run is healthy

The first evaluation lands at epoch 0 and is meaningless (FID in the hundreds). What to
look at instead, on the first few hundred steps:

| Signal | Healthy | What it means if not |
|---|---|---|
| `fm_loss` | decreasing | the flow-matching objective itself is broken |
| `ssl_loss` | present and negative, drifting toward $-1$ | $-1$ is perfect cosine alignment; a flat value means the head is not learning |
| `p_s_std` | order $1$ | collapsing toward $0.01$ is the BYOL/SimSiam degenerate solution — the projection has gone constant |
| `proj_eff_rank` | well above 1 | the projection has collapsed to a low-dimensional subspace |

`p_s_std` is the one to watch. On the stop-gradient path something has to prevent the
degenerate constant solution, since there is no momentum encoder and no negatives. In an
early configuration without the projector's normalization, dropping the VICReg variance
term collapsed FID from 2.18 to 5.02. The final head has both spatial-norm and a trailing
LayerNorm, which is why `--cross_timestep_lambda_var 0` only costs 0.02 there — but a run
whose `p_s_std` falls to ~0.01 has collapsed regardless and will not recover.

For the Self-Flow arms there is one more: `tau_marginal_mean` should sit at ≈0.331, the
same as the baseline's mean timestep. A different value means the dual-timestep
construction has shifted the noise distribution the generator trains on, which would make
any FID comparison against SiamFlow uninterpretable.

### Out of memory

The L/16 configuration runs at roughly 76 GB of 79 GB. If a variant adds a second
alignment head or an EMA teacher it will not fit; pass `--grad_checkpointing` (recomputes
block activations in the backward pass, bitwise-identical here since dropout is 0, ~20–30%
slower). If that is still not enough:

```bash
PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True bash scripts/...
```

Reducing `--batch_size` also works but changes the effective batch and therefore the
learning-rate recipe, so the resulting FID is no longer comparable to the reported numbers.

### Calling `main_jit.py` directly

The full method is one flag group on top of the baseline command:

```bash
torchrun --standalone --nproc_per_node=8 main_jit.py \
  --model JiT-L/16 \
  --proj_dropout 0.0 \
  --P_mean -0.8 --P_std 0.8 \
  --img_size 256 --noise_scale 1.0 \
  --batch_size 128 --blr 5e-5 \
  --epochs 600 --warmup_epochs 5 --grad_clip 1.0 \
  --use_cross_timestep \
  --cross_timestep_align_layer 4 \
  --cross_timestep_align_layer_teacher 18 \
  --cross_timestep_lambda_ssl 0.5 \
  --cross_timestep_lambda_var 1.0 \
  --cross_timestep_var_gamma 1.0 \
  --cross_timestep_conv_proj \
  --cross_timestep_spatial_norm \
  --gen_bsz 2048 --num_images 50000 \
  --cfg 2.4 --interval_min 0.1 --interval_max 1.0 \
  --output_dir $OUTPUT_DIR --resume $OUTPUT_DIR \
  --data_path $DATA_PATH --online_eval
```

Every other flag matches the baseline. The student/teacher blocks must be set explicitly:
`--cross_timestep_align_layer` defaults to 6, and `--cross_timestep_align_layer_teacher`
defaults to 0, which mirrors the student — a symmetric 6→6 alignment, not the 4→18 method.

### Multi-node

```bash
NNODES=4 NODE_RANK=$RANK MASTER_ADDR=$HEAD_IP MASTER_PORT=29500 \
DATA_PATH=/data/imagenet \
  bash scripts/baseline/train_multinode_baseline.sh
```

The multi-node launchers pass `--nnodes`/`--node_rank`/`--rdzv_endpoint` through from those
variables. Only `train_multinode_baseline.sh` rescales `blr` linearly by
`NPROC_PER_NODE * NNODES` to hold the absolute learning rate fixed; `train_multinode.sh` and
`train_multinode_blurring.sh` keep a fixed `--blr 5e-5`, so adjust it yourself if you change
the node count.

## Evaluation

Sampling-only, from a trained checkpoint directory:

```bash
torchrun --standalone --nproc_per_node=8 main_jit.py \
  --model JiT-L/16 \
  --img_size 256 --noise_scale 1.0 \
  --use_cross_timestep \
  --cross_timestep_align_layer 4 --cross_timestep_align_layer_teacher 18 \
  --cross_timestep_conv_proj --cross_timestep_spatial_norm \
  --gen_bsz 256 --num_images 50000 \
  --cfg 2.4 --interval_min 0.1 --interval_max 1.0 \
  --output_dir $CKPT_DIR --resume $CKPT_DIR \
  --data_path $DATA_PATH --evaluate_gen
```

The model-construction flags must match training: the checkpoint load is strict, so a
baseline checkpoint needs the `--use_cross_timestep` group omitted.

## Repository map

The method itself is small and lives in three places.

| Path | What is there |
|---|---|
| `denoiser.py` → `_forward_cross_timestep` | the two-view forward: draw two timesteps with independent noise, run the gradient (student) and stop-grad (teacher) passes through the same network, capture the asymmetric block features |
| `util/cross_timestep.py` → `CrossTimestepHead` | the auxiliary head: 1×1 → GELU → 3×3 conv projector (`conv_proj`), per-sample spatial-norm over the patch-token grid (`spatial_norm`), SimSiam predictor, VICReg variance term |
| `main_jit.py` | argparse surface (`--cross_timestep_*`), training loop, online FID |
| `model_jit.py` | the JiT transformer backbone (unchanged from upstream) |

Both the forward and the head touch only the projection path. The velocity prediction and
the sampler are untouched, which is why the gain costs nothing at inference.

### Launchers

`scripts/` is organized by research direction. Each launcher is a single self-contained
run; the filename says what it is.

| Directory | Contents |
|---|---|
| `scripts/baseline/` | unmodified JiT baselines, single- and multi-node |
| `scripts/xts/` | cross-timestep self-alignment — **the SiamFlow method** and its full ablation grid (layer pairs, iREPA head decomposition, noise/gap/teacher/collapse controls, multi-layer alignment, JEPA and class-token variants) |
| `scripts/selfflow/` | Self-Flow ported to pixel-space JiT, as a competing encoder-free baseline (see below) |
| `scripts/analysis/` | the six eval-only analyses (see below) |
| `scripts/data/` | ImageNet val preparation |

The remaining directories are **negative results**, kept for the record. None of them beat
the baseline; do not start from them.

| Directory | Direction | Outcome |
|---|---|---|
| `scripts/asymflow/` | asymmetric frequency-scheduled flow, v1–v7 | all below baseline |
| `scripts/blurring/` | learned frequency-mask forward process | no gain |
| `scripts/cflb/` | deferred class injection at block 16 | much worse — early class conditioning is load-bearing |
| `scripts/ssl/` | in-model DINO, representation conditioning | far below baseline |
| `scripts/fid/` | dispersive loss, ΔFM, and other encoder-free regularizers | no gain |
| `scripts/ret/` | reference-tempered guidance (RET / RET-C / RET-S) | at or below baseline |
| `scripts/smp/` | sampler-side manifold pull (SMP-v2) | no gain |

## Comparisons still in flight

Two encoder-free directions are implemented and launched but not yet resolved. Their
numbers are not in the tables above, and the code is here so the comparison is
reproducible rather than asserted.

### Self-Flow on pixel-space JiT

[Self-Flow](https://bfl.ai/research/self-flow) (Chefer et al., 2026) is the closest
published encoder-free method: it also aligns a generator's own features across noise
levels with no external model. It differs from SiamFlow in how the two views are built.
Self-Flow applies *Dual-Timestep Scheduling* — a subset of patch tokens is noised at a
second, independent timestep on the same forward — and aligns the resulting mixed view to
a uniformly-noised cleaner view. SiamFlow instead noises the whole image twice at two
timesteps with independent noise. The paper reports latent-space SiT-XL/2; this is a
pixel-space JiT port.

| Launcher | Arm |
|---|---|
| `scripts/selfflow/train_single_selfflow_full_L_sg.sh` | full Self-Flow, stop-gradient teacher |
| `scripts/selfflow/train_single_selfflow_full_L_ema.sh` | full Self-Flow, EMA teacher (the paper's choice, decay 0.9999) |
| `scripts/selfflow/train_single_siam_plus_mask_L.sh` | SiamFlow with only the student view swapped for the dual-timestep one |
| `scripts/selfflow/train_single_selfflow_L_r{25,50}.sh` | Dual-Timestep Scheduling alone, no alignment term |

Both teachers are run because the paper's EMA choice is the one that does *worse* on this
backbone in our own ablation (2.51 vs 2.18 for stop-gradient, §`tab:abl_teacher`); running
only the paper's setting would hand the competitor a configuration we already know is bad
here. The better of the two is the number to quote.

Three deliberate deviations, each of which *favors* Self-Flow and should be stated when the
comparison is reported: it gets our conv-projector and spatial-norm head (worth 2.18→2.13)
and our VICReg guard, neither of which the paper uses; and it gets our tuned 4→18 layer
pair rather than the paper's 0.3D→0.7D (7→17 at depth 24). One deviation goes the other
way and is off by default: Self-Flow's Eq. 5 shares a single noise draw between the two
views, which leaves the unmasked majority of tokens bit-identical across them;
`--selfflow_indep_noise` switches to an independent draw, and results with that flag are a
variant, not Self-Flow.

Implementation: `denoiser.py` → `_forward_selfflow_rep`, enabled by `--use_selfflow`
together with `--selfflow_lambda_rep > 0` (the alignment head comes from the
`--cross_timestep_*` flags, so the two methods are parameter-matched).

```bash
export DATA_PATH=/path/to/imagenet OUTPUT_ROOT=/scratch/siamflow

bash scripts/selfflow/train_single_selfflow_full_L_sg.sh     # stop-grad teacher
bash scripts/selfflow/train_single_selfflow_full_L_ema.sh    # EMA teacher (paper's)
bash scripts/selfflow/train_single_siam_plus_mask_L.sh       # SiamFlow + masked view
```

**Convention note.** Self-Flow uses `x_t = (1-t)x_0 + t x_1`, so `t=1` is pure noise and
its teacher takes `tau_min = min(t,s)`. JiT uses `z = t x_0 + (1-t) e`, so `t=1` is clean
and the teacher must take `max`. Getting this backwards makes the teacher *noisier* than
the student and silently defeats the method without raising an error.

### Multi-layer alignment

The layer sweep separates the two alignment axes. Holding the teacher at block 18 and
sweeping the student block spans 0.21 FID; holding the student at block 4 and sweeping the
teacher spans 0.04. The student depth is the consequential axis, so a multi-layer variant
should spread over the student side and hold the teacher fixed:

```bash
bash scripts/xts/train_single_xts_L_multi_46to18_irepa.sh    # {4,6}   -> 18
bash scripts/xts/train_single_xts_L_multi_468to18_irepa.sh   # {4,6,8} -> 18
```

Each pair gets its own head and the per-pair losses are averaged, so `lambda_ssl` keeps its
single-pair scale. One extra projector per pair, no extra forward pass. Read the two
together: if `{4,6}` helps and `{4,6,8}` does not, the gain saturates and block 8 (the
weakest of the three on its own) is diluting the average.

Implementation: `denoiser.py` → `_forward_cross_timestep_multilayer`, enabled by
`--cross_timestep_align_layers 4,6 --cross_timestep_align_layers_teacher 18,18`.
`scripts/xts/train_single_xts_L_multi_4_6to18_20.sh` is an earlier variant that spreads over
both axes and uses the older MLP head; it is not matched to the 2.13 configuration.

### Memory

The 2.13 configuration already sits at roughly 76 GB of 79 GB on an H100. Adding a second
alignment head, or an EMA teacher (a full backbone copy), overflows it. The three launchers
that do so pass `--grad_checkpointing`, which recomputes block activations in the backward
pass. With `attn_dropout` and `proj_dropout` at 0 there is no randomness inside a block, so
recompute is bitwise-identical and the batch size — and therefore comparability with 2.13 —
is unchanged. The cost is roughly 20–30% slower training.

## Analysis

Six eval-only analyses (no training, no 50k sampling) probe *where* the gain comes from.
All six compare the same three checkpoints, so set them once:

```bash
export CKPT_BASELINE=$OUTPUT_ROOT/JiT-L16-baseline-ctrl/checkpoint-last.pth
export CKPT_CORE=$OUTPUT_ROOT/JiT-L16-xts-asym-4to18/checkpoint-last.pth
export CKPT_FULL=$OUTPUT_ROOT/JiT-L16-xts-4to18-irepa/checkpoint-last.pth

bash scripts/analysis/run_all_analysis.sh          # all of them, in priority order
bash scripts/analysis/run_all_analysis.sh probe    # or one by name
```

| Analysis | Question |
|---|---|
| `run_freq_band.sh` | at which spatial frequencies and noise levels does the denoising error drop? |
| `run_probe.sh` | linear-probe top-1 over (align layer × eval t) — do the features become more content-predictive? |
| `run_ode_geom.sh` | does the alignment distort the velocity field, or leave it near-FM-optimal? |
| `run_spatial_viz.sh` | is the aligned block-18 feature map spatially coherent, and does a token shuffle destroy it? |
| `run_pca_grid.sh` | PCA feature maps and Moran's I across (block × timestep) |
| `run_attn_viz.sh` | attention dispersion vs layer (appendix; a null result here is expected and on-thesis) |

Each script prints its own CONFIRM/REFUTE reading criteria before exiting. Several were
designed so that a null result is informative; read those criteria rather than the figures
alone.

## Acknowledgements

Built on the PyTorch/GPU re-implementation of JiT by Tianhong Li and Kaiming He.

```bibtex
@article{li2025jit,
  title={Back to Basics: Let Denoising Generative Models Denoise},
  author={Li, Tianhong and He, Kaiming},
  journal={arXiv preprint arXiv:2511.13720},
  year={2025}
}
```

## License

See [LICENSE](LICENSE).
