# SiamFlow

**Revisiting Momentum Teachers for Pixel-Space Generative Self-Alignment**  
Le Zhang · Ning Mang · Aishwarya Agrawal

Minimal PyTorch training code for SiamFlow and the paper's JiT implementations of SRA and Self-Flow. The release contains three fixed JiT-L/16 recipes on ImageNet 256 × 256, with independent launch scripts. Ablation and diagnostic pipelines are omitted.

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

## Method configurations

| Setting | SiamFlow | SRA on JiT (adapted) | Self-Flow on JiT |
|---|---|---|---|
| Training teacher backbone | Current online backbone | EMA, decay 0.9999 | EMA, decay 0.9999 |
| Student → teacher block (one-based) | 4 → 18 | 6 → 16 | 7 → 17 |
| Alignment weight | 0.5 | 0.2 | 0.8 |
| Projector | Shared 1×1–GELU–3×3–LN | Shared Linear–GELU–Linear–LN | Student Linear–SiLU–Linear |
| Predictor | Student, conditioned on both timesteps | Student, conditioned on both timesteps | None |
| Token standardization | Yes | No | No |
| Variance loss weight | 1.0 | 0 | 0 |
| Noise across views | Independent | Shared | Shared |
| Teacher timestep | Student + uniform gap, cap 1.0 | Student + uniform gap, cap 0.2 | Cleaner of two independent draws |
| Dual-timestep token mask | None | None | Bernoulli probability 0.25 |

The SRA script implements the **adapted SRA recipe evaluated in this paper**, including its shared projector and timestep-conditioned predictor. Self-Flow uses its separate student projection head and per-token timestep conditioning through JiT's adaLN. In all recipes, a larger timestep means a cleaner view. The generation loss is velocity MSE derived from clean-image prediction, with denominator `max(1 − t, 0.05)`.

The sampling EMA is separate from the training teacher. All three methods maintain a sampling-EMA backbone with decay 0.9999. Alignment heads are used during training; generation uses the JiT backbone.

## Sample

```bash
python sample.py \
  --checkpoint outputs/siamflow/checkpoint-last.pth \
  --output-dir samples/siamflow \
  --num-images 50000 --batch-size 64
```

Sampling uses 50 Heun steps (final step Euler), CFG 2.4 on the open interval (0.1, 1), and the sampling-EMA weights. Labels cycle through the 1,000 classes, giving 50 images per class at 50,000 images. The script writes PNGs; benchmark metric computation is not bundled with this minimal training release.

## Paper

Read the [preprint PDF](paper/siamflow.pdf). The non-anonymous preprint source is in [`paper/main.tex`](paper/main.tex), with all referenced figures and a prebuilt bibliography (`main.bbl`). Select `main.tex` as the root document in Overleaf. With a local TeX installation:

```bash
cd paper
latexmk -pdf main.tex
```

The template is adapted for a preprint and does not assert conference acceptance. Affiliations follow RiT: Mila–Québec AI Institute, UdeM (Le Zhang and Aishwarya Agrawal); Utrecht University (Ning Mang); Canada CIFAR AI Chair (Aishwarya Agrawal).

## Validation

The extracted training objectives were checked against the source implementation on small CPU models: all three losses and parameter gradients matched within numerical tolerance. Activation checkpointing, uniform scalar/per-token timestep equivalence, sampling and two-process CPU DDP updates were also checked. These are software checks; this release has not been retrained for 600 epochs or validated on a multi-GPU CUDA node.

## Acknowledgments and license

The backbone and utilities derive from [JiT](https://github.com/LTH14/JiT), with its original MIT license retained in [`LICENSE`](LICENSE). JiT builds on [SiT](https://github.com/willisma/SiT) and [LightningDiT](https://github.com/hustvl/LightningDiT). The center crop follows [ADM](https://github.com/openai/guided-diffusion). The Self-Flow port follows the JiT implementation referenced in the paper. Bibliographic references for SRA, Self-Flow and JiT are included in the paper. The code license does not assign a license to the manuscript or third-party figures/templates.
