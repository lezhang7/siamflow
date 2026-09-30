"""Generate images from the sampling-EMA backbone saved by train.py."""
import argparse
from pathlib import Path
import torch
import numpy as np
from PIL import Image
from denoiser import sample
from model_jit import build_jit


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--checkpoint', type=Path, required=True)
    p.add_argument('--output-dir', type=Path, default=Path('samples'))
    p.add_argument('--num-images', type=int, default=50000)
    p.add_argument('--batch-size', type=int, default=64)
    p.add_argument('--steps', type=int, default=50)
    p.add_argument('--cfg', type=float, default=2.4)
    p.add_argument('--seed', type=int, default=0)
    args = p.parse_args()
    if min(args.num_images, args.batch_size, args.steps) < 1:
        p.error('Image count, batch size and steps must be positive')
    if args.output_dir.exists() and any(args.output_dir.iterdir()):
        p.error('Output directory must be empty to avoid mixing image sets')
    if not torch.cuda.is_available():
        raise RuntimeError('Sampling requires an NVIDIA CUDA GPU')
    torch.manual_seed(args.seed)
    saved = torch.load(args.checkpoint, map_location='cpu', weights_only=True)
    net = build_jit().cuda().eval().requires_grad_(False)
    net.load_state_dict(saved['sampling_ema'])
    args.output_dir.mkdir(parents=True, exist_ok=True)
    for start in range(0, args.num_images, args.batch_size):
        end = min(start + args.batch_size, args.num_images)
        labels = torch.arange(start, end, device='cuda') * 1000 // args.num_images
        with torch.autocast('cuda', dtype=torch.bfloat16):
            images = sample(net, labels, args.steps, args.cfg)
        for index, image in enumerate(images, start):
            pixels = ((image.float() + 1) / 2).cpu().permute(1, 2, 0).numpy()
            pixels = np.round(np.clip(pixels * 255, 0, 255)).astype(np.uint8)
            Image.fromarray(pixels).save(args.output_dir / f'{index:06d}.png')
        print(f'{end}/{args.num_images}', flush=True)


if __name__ == '__main__':
    main()
