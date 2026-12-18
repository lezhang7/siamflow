# SiamFlow

**Revisiting Momentum Teachers for Pixel-Space Generative Self-Alignment**  
Le Zhang · Mang Ning · Aishwarya Agrawal

PyTorch training and evaluation code for JiT-L/16 on ImageNet 256 × 256. Run the paper's **matched online and EMA teacher comparisons** for SiamFlow and our JiT adaptation of SRA, or train the Self-Flow adaptation.

The repository provides launch scripts, sampling, and FID/IS evaluation. It does not include pretrained checkpoints, ImageNet data, other model sizes or resolutions, the full ablation suite, or the retrieval and gradient diagnostics.

![Figure 1: SiamFlow shares one online backbone across two views; ImageNet-256 JiT-L/16 generation results.](assets/figure1-overview.png)

**Figure 1 — Overview.** SiamFlow aligns two noisy views using the online generator. The paper reports FID **2.13** with online targets, **2.33** with a matched EMA teacher, and **2.39** without alignment.

[Setup](#setup) · [Train](#train) · [How it works](#how-it-works) · [Evaluation](#evaluation)

## Setup

Use Python 3.10–3.12 and NVIDIA GPUs with CUDA support. Install PyTorch for your CUDA environment, then the remaining dependencies:

```bash
git clone https://github.com/lezhang7/siamflow.git
cd siamflow
python -m venv .venv
source .venv/bin/activate
pip install torch==2.5.1 torchvision==0.20.1 --index-url https://download.pytorch.org/whl/cu124
pip install -r requirements.txt
```

Arrange the ImageNet training images as follows:

```text
/path/to/imagenet/
└── train/
    ├── n01440764/
    │   ├── image1.JPEG
    │   └── ...
    └── ...  (1,000 class directories)
```

The loader uses the ADM center crop, random horizontal flips and pixel normalization to [−1, 1].

## Train

Set the dataset location, then run each command as a separate training job:

```bash
export IMAGENET_PATH=/path/to/imagenet
bash scripts/train_siamflow.sh
bash scripts/train_siamflow_ema.sh
```

| Recipe | Training teacher | Command | Default output | Paper FID ↓ |
| --- | --- | --- | --- | ---: |
| SiamFlow | Online | `bash scripts/train_siamflow.sh` | `outputs/siamflow` | 2.13 |
| SiamFlow | EMA | `bash scripts/train_siamflow_ema.sh` | `outputs/siamflow_ema` | 2.33 |
| SRA on JiT | Online | `bash scripts/train_sra_online.sh` | `outputs/sra_online` | 2.24 |
| SRA on JiT | EMA | `bash scripts/train_sra.sh` | `outputs/sra` | 2.36 |
| Self-Flow on JiT | EMA | `bash scripts/train_selfflow.sh` | `outputs/selfflow` | 2.46 |

Within each pair, the scripts select `--teacher online` or `--teacher ema` in [train.py](train.py). Both use the same student, alignment head, noise sampling, loss weights and training schedule. The default seed is 0. Use identical overrides for both runs and separate output directories.

- **Online:** the student backbone also computes the target, with gradients stopped.
- **EMA:** a frozen copy of the backbone computes the target. After each optimizer step, [denoiser.py](denoiser.py) updates its weights with decay 0.9999 and copies the student buffers. Both views still share one trainable projector; only the student uses the predictor.

Each script defaults to **8 GPUs × 128 images**, 600 epochs, a 5-epoch linear learning-rate warmup, AdamW with β=(0.9, 0.95), zero weight decay and gradient clipping at 1.0. The learning rate is `5e-5 × global_batch / 256` (2e-4 at the default batch). Training uses bfloat16. Activation checkpointing is enabled by default for Self-Flow; add `--grad-checkpointing` to both runs of a matched pair to reduce memory use.

Set `GPUS`, `BATCH_SIZE` (per GPU) and `OUTPUT_DIR` as needed. Changing the global batch changes the training configuration. For example:

```bash
GPUS=1 BATCH_SIZE=4 OUTPUT_DIR=outputs/local bash scripts/train_siamflow.sh
```

Pass additional trainer options after the script name. Save/resume and optional block compilation are available:

```bash
bash scripts/train_siamflow.sh --resume outputs/siamflow/checkpoint-last.pth
bash scripts/train_siamflow_ema.sh --resume outputs/siamflow_ema/checkpoint-last.pth
bash scripts/train_siamflow.sh --compile
python train.py --help
```

Training writes `config.json` and `train.jsonl` to the run directory. Every 5 epochs and at the end, it replaces `checkpoint-last.pth` with the model, optimizer, sampling EMA, training teacher (if applicable), epoch and RNG state. Resume with the same method and teacher. Earlier checkpoints without a teacher field use the original defaults: online for SiamFlow and EMA for SRA and Self-Flow.

## How it works

![Figure 2: SRA and Self-Flow use EMA teachers, while SiamFlow shares an online backbone and projector.](assets/figure2-self-alignment.png)

**Figure 2 — Self-alignment designs.** SiamFlow uses an online teacher, a shared projector, token standardization and a student predictor. Dashed paths stop gradients. Panels (a) and (b) show the original SRA and Self-Flow designs; the SRA adaptation implemented here retains a shared projector and a timestep-conditioned predictor.

![Figure 3: SiamFlow training graph, aligning block-4 student features to block-18 stop-gradient targets from a cleaner view.](assets/figure3-training.png)

**Figure 3 — Training graph.** The two views share backbone weights. Student features from block 4 predict stop-gradient targets from block 18 of a cleaner view, alongside the flow-matching loss. The alignment head is discarded after training, so sampling uses the JiT backbone alone.

## Evaluation

Generate **50,000 images** and compute **FID and Inception Score (IS)** for each checkpoint. These commands score the saved weights, not the best FID over training. To compare multiple epochs, keep a copy of each checkpoint before the next save and use a distinct evaluation directory for each.

```bash
bash scripts/evaluate.sh outputs/siamflow/checkpoint-last.pth
bash scripts/evaluate.sh outputs/siamflow_ema/checkpoint-last.pth
# The same entry point accepts SRA and Self-Flow checkpoints:
# bash scripts/evaluate.sh outputs/sra/checkpoint-last.pth
# bash scripts/evaluate.sh outputs/sra_online/checkpoint-last.pth
# bash scripts/evaluate.sh outputs/selfflow/checkpoint-last.pth
```

The script downloads JiT's ImageNet-256 reference statistics on first use, samples images, then writes `metrics.json` alongside the sample directory. It uses the [JiT torch-fidelity fork](https://github.com/LTH14/torch-fidelity) installed by `requirements.txt`. Inception weights are downloaded automatically on first evaluation.

All runs use the **sampling-EMA backbone** (decay 0.9999) for evaluation, regardless of the training teacher. Sampling uses 50 Heun steps with a final Euler step and CFG 2.4 on the open interval (0.1, 1). Labels are balanced across 1,000 classes, with 50 images per class.

Set the output directory or batch size as needed; each sampling invocation requires an empty image directory:

```bash
OUTPUT_DIR=outputs/siamflow/eval BATCH_SIZE=32 \
  bash scripts/evaluate.sh outputs/siamflow/checkpoint-last.pth
```

The two Python entry points can also be run separately:

```bash
python sample.py \
  --checkpoint outputs/siamflow/checkpoint-last.pth \
  --output-dir samples/siamflow --num-images 50000 --batch-size 64
python evaluate.py \
  --images samples/siamflow \
  --fid-statistics-file fid_stats/jit_in256_stats.npz \
  --output outputs/siamflow/metrics.json
```

`sample.py` generates PNGs; `evaluate.py` scores an existing image directory without resampling. Evaluation runs separately from training. The default metric check requires exactly 50,000 PNGs; smaller counts may be supplied with `--num-images` for smoke checks, but are not comparable to the reported FID-50K results. For an offline environment, provide the reference file through `FID_STATISTICS_FILE` and pass `--inception-weights` to `evaluate.py`.

## Acknowledgments and license

The backbone and utilities derive from [JiT](https://github.com/LTH14/JiT), with its original MIT license retained in [`LICENSE`](LICENSE). JiT builds on [SiT](https://github.com/willisma/SiT) and [LightningDiT](https://github.com/hustvl/LightningDiT). The center crop follows [ADM](https://github.com/openai/guided-diffusion). The Self-Flow port follows the JiT implementation referenced in the paper.
