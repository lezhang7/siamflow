"""Compute ImageNet-256 FID and IS using the original JiT evaluation backend."""
import argparse
import json
from pathlib import Path

import numpy as np
import torch


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--images', type=Path, required=True)
    p.add_argument('--fid-statistics-file', type=Path, required=True)
    p.add_argument('--output', type=Path, default=Path('outputs/metrics.json'))
    p.add_argument('--num-images', type=int, default=50000)
    p.add_argument('--batch-size', type=int, default=64)
    p.add_argument('--cpu', action='store_true')
    p.add_argument('--inception-weights', type=Path)
    args = p.parse_args()
    if args.num_images < 10 or args.batch_size < 1:
        p.error('At least 10 images and a positive batch size are required')
    if not args.images.is_dir():
        p.error(f'Image directory not found: {args.images}')
    images = list(args.images.glob('*.png'))
    if len(images) != args.num_images:
        p.error(f'Expected {args.num_images} PNG images, found {len(images)}')
    if not args.fid_statistics_file.is_file():
        p.error(f'Reference statistics not found: {args.fid_statistics_file}')
    with np.load(args.fid_statistics_file, allow_pickle=False) as stats:
        if stats['mu'].shape != (2048,) or stats['sigma'].shape != (2048, 2048):
            p.error('Expected Inception-2048 reference statistics (mu and sigma)')
    if not args.cpu and not torch.cuda.is_available():
        p.error('CUDA is unavailable; use --cpu for CPU metric computation')
    import torch_fidelity
    from torch_fidelity.defaults import DEFAULTS
    if 'fid_statistics_file' not in DEFAULTS:
        p.error('Install the JiT torch-fidelity fork from requirements.txt')
    metrics = torch_fidelity.calculate_metrics(
        input1=str(args.images), input2=None,
        fid_statistics_file=str(args.fid_statistics_file),
        cuda=not args.cpu, batch_size=args.batch_size,
        isc=True, fid=True, kid=False, prc=False, verbose=True,
        samples_find_ext='png', samples_find_deep=False, cache=False,
        feature_extractor_weights_path=(str(args.inception_weights)
                                        if args.inception_weights else None),
    )
    result = {
        'num_images': args.num_images,
        'images': str(args.images.resolve()),
        'fid_statistics_file': str(args.fid_statistics_file.resolve()),
        **{key: float(value) for key, value in metrics.items()},
    }
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(result, indent=2, allow_nan=False) + '\n')
    print(json.dumps(result, indent=2))


if __name__ == '__main__':
    main()
