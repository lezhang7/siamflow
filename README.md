# SiamFlow

**Revisiting Momentum Teachers for Pixel-Space Generative Self-Alignment**  
Le Zhang · Ning Mang · Aishwarya Agrawal

Minimal PyTorch training code for SiamFlow and the paper's JiT implementations of SRA and Self-Flow. The release contains three fixed JiT-L/16 recipes on ImageNet 256 × 256, with independent launch scripts. Ablation and diagnostic pipelines are omitted.

![Figure 1: SiamFlow shares one online backbone across two views; ImageNet-256 JiT-L/16 generation results.](assets/figure1-overview.png)

**Figure 1 — Overview.** SiamFlow aligns two noisy views using the current generator. On ImageNet 256 × 256 with JiT-L/16, it achieves FID **2.13**, compared with **2.39** for the unaligned baseline. The plot shows the paper's recipe comparisons after 600 epochs.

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

The loader uses the ADM center crop, random horizontal flips and pixel normalization to [−1, 1]. ImageNet data and pretrained checkpoints are not included.

## Train

Set the dataset location once, then launch the desired method:

```bash
export IMAGENET_PATH=/path/to/imagenet
bash scripts/train_siamflow.sh
```

```bash
bash scripts/train_sra.sh
```

```bash
bash scripts/train_selfflow.sh
```

Each script defaults to **8 GPUs × 128 images**, 600 epochs, a 5-epoch linear learning-rate warmup, AdamW with β=(0.9, 0.95), zero weight decay and gradient clipping at 1.0. The learning rate is `5e-5 × global_batch / 256` (2e-4 at the default batch). Training uses bfloat16 and activation checkpointing. An 8-GPU node with approximately 80 GB per GPU is the intended configuration; actual memory use depends on the runtime.

Set `GPUS`, `BATCH_SIZE` (per GPU) and `OUTPUT_DIR` as needed. Changing the global batch changes the training configuration. For example:

```bash
GPUS=1 BATCH_SIZE=4 OUTPUT_DIR=outputs/local bash scripts/train_siamflow.sh
```

Pass additional trainer options after the script name. Save/resume and optional block compilation are available:

```bash
bash scripts/train_siamflow.sh --resume outputs/siamflow/checkpoint-last.pth
bash scripts/train_siamflow.sh --compile
python train.py --help
```

Checkpoints are saved every 5 epochs and at the end, with model, optimizer, sampling EMA, training teacher (where applicable), epoch and RNG state. `checkpoint-last.pth` is atomically replaced. Resume expects this release's checkpoint format. Each run writes its configuration and training losses to its output directory. Use separate output directories for separate runs.

## How it works

![Figure 2: Published SRA and Self-Flow designs use EMA teachers, while SiamFlow shares an online backbone and projector.](assets/figure2-self-alignment.png)

**Figure 2 — Self-alignment designs.** SiamFlow uses an online teacher, a shared projector, token standardization and a student predictor. Dashed paths stop gradients. Panels (a) and (b) show the published SRA and Self-Flow designs; the SRA adaptation implemented here retains a shared projector and a timestep-conditioned predictor.

![Figure 3: SiamFlow training graph, aligning block-4 student features to block-18 stop-gradient targets from a cleaner view.](assets/figure3-training.png)

**Figure 3 — Training graph.** The two views share backbone weights. Student features from block 4 predict stop-gradient targets from block 18 of a cleaner view, alongside the flow-matching loss. The alignment head is discarded after training, so sampling uses the JiT backbone alone.

## Evaluation

Generate **50,000 images** and compute **FID and Inception Score (IS)** from any of the three methods' checkpoints:

```bash
bash scripts/evaluate.sh outputs/siamflow/checkpoint-last.pth
# The same entry point accepts SRA and Self-Flow checkpoints:
# bash scripts/evaluate.sh outputs/sra/checkpoint-last.pth
# bash scripts/evaluate.sh outputs/selfflow/checkpoint-last.pth
```

The script downloads JiT's ImageNet-256 reference statistics on first use, samples images, then writes `metrics.json` alongside the sample directory. It uses the [JiT torch-fidelity fork](https://github.com/LTH14/torch-fidelity) installed by `requirements.txt`. Inception weights are downloaded automatically on first evaluation.

Sampling uses the **sampling-EMA backbone** (decay 0.9999), 50 Heun steps with a final Euler step, and CFG 2.4 on the open interval (0.1, 1). Labels are balanced across 1,000 classes, with 50 images per class. The sampling EMA is separate from the EMA teacher used during training by SRA and Self-Flow.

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
