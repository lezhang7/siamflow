"""ImageNet trainer for SiamFlow, its matched EMA control, SRA and Self-Flow."""
import argparse
import copy
import json
import os
from pathlib import Path
import random
import time
from functools import partial

import numpy as np
import torch
import torch.distributed as dist
from torch.nn.parallel import DistributedDataParallel as DDP
from torch.utils.data import DataLoader, DistributedSampler
from torchvision import datasets, transforms

from denoiser import Denoiser, resolve_teacher, update_ema
from model_jit import build_jit
from util.crop import center_crop_arr


def arguments():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--method', choices=['siamflow', 'sra', 'selfflow'], required=True)
    p.add_argument('--teacher', choices=['online', 'ema'],
                   help='Alignment backbone: SiamFlow defaults to online, SRA to ema; Self-Flow requires ema')
    p.add_argument('--data-path', type=Path, required=True, help='ImageNet root containing train/<class>/*.JPEG')
    p.add_argument('--output-dir', type=Path, help='Defaults to a separate directory per recipe under outputs/')
    p.add_argument('--batch-size', type=int, default=128, help='Per-GPU batch size')
    p.add_argument('--epochs', type=int, default=600)
    p.add_argument('--warmup-epochs', type=int, default=5)
    p.add_argument('--blr', type=float, default=5e-5, help='Learning rate at global batch 256')
    p.add_argument('--num-workers', type=int, default=12)
    p.add_argument('--seed', type=int, default=0)
    p.add_argument('--save-every', type=int, default=5)
    p.add_argument('--log-every', type=int, default=100)
    p.add_argument('--resume', type=Path, help='Resume a checkpoint produced by this release')
    p.add_argument('--grad-checkpointing', action='store_true', help='Reduce activation memory')
    p.add_argument('--compile', action='store_true', help='Compile transformer block forwards')
    args = p.parse_args()
    try:
        args.teacher = resolve_teacher(args.method, args.teacher)
    except ValueError as error:
        p.error(str(error))
    if args.output_dir is None:
        name = args.method
        if args.teacher != resolve_teacher(args.method):
            name += '_' + args.teacher
        args.output_dir = Path('outputs') / name
    return args


def main(args):
    if not torch.cuda.is_available():
        raise RuntimeError('Training requires an NVIDIA CUDA GPU; CPU tests are separate.')
    if min(args.batch_size, args.epochs, args.save_every, args.log_every) < 1 or args.warmup_epochs < 0:
        raise ValueError('Batch size, epochs and intervals must be positive; warmup cannot be negative')
    rank, world = int(os.environ.get('RANK', 0)), int(os.environ.get('WORLD_SIZE', 1))
    local_rank = int(os.environ.get('LOCAL_RANK', 0))
    torch.cuda.set_device(local_rank)
    if world > 1:
        dist.init_process_group('nccl')
    device = torch.device('cuda', local_rank)
    torch.manual_seed(args.seed + rank)
    np.random.seed(args.seed + rank)
    random.seed(args.seed + rank)
    torch.backends.cudnn.benchmark = True
    transform = transforms.Compose([transforms.Lambda(partial(center_crop_arr, image_size=256)),
        transforms.RandomHorizontalFlip(), transforms.ToTensor(),
        transforms.Normalize((.5, .5, .5), (.5, .5, .5))])
    dataset = datasets.ImageFolder(args.data_path / 'train', transform=transform)
    if len(dataset.classes) != 1000:
        raise ValueError(f'Expected 1000 ImageNet classes; found {len(dataset.classes)}')
    sampler = DistributedSampler(dataset, num_replicas=world, rank=rank, shuffle=True, seed=args.seed)
    loader = DataLoader(dataset, sampler=sampler, batch_size=args.batch_size,
        num_workers=args.num_workers, pin_memory=True, drop_last=True)
    if not len(loader):
        raise ValueError('No complete training batch; check data path and batch size')
    net = build_jit(grad_checkpointing=args.grad_checkpointing)
    model = Denoiser(net, args.method, args.teacher).to(device)
    lr = args.blr * args.batch_size * world / 256
    optimizer = torch.optim.AdamW([p for p in model.parameters() if p.requires_grad],
                                 lr=lr, betas=(.9, .95), weight_decay=0.)
    start_epoch = 0
    saved = None
    if args.resume:
        saved = torch.load(args.resume, map_location='cpu', weights_only=True)
        if saved['config']['method'] != args.method:
            raise ValueError('Checkpoint method does not match --method')
        saved_teacher = resolve_teacher(args.method, saved['config'].get('teacher'))
        if saved_teacher != args.teacher:
            raise ValueError(f'Checkpoint uses {saved_teacher} targets, but --teacher is {args.teacher}')
        model.load_state_dict(saved['model'])
        optimizer.load_state_dict(saved['optimizer'])
        start_epoch = saved['epoch'] + 1
    # DDP synchronizes the backbone before the sampling EMA is initialized.
    wrapped = DDP(model, device_ids=[local_rank], broadcast_buffers=False) if world > 1 else model
    sampling_ema = copy.deepcopy(model.net).eval().requires_grad_(False)
    if saved:
        sampling_ema.load_state_dict(saved['sampling_ema'])
        rngs = saved.get('rng', [])
        if len(rngs) == world:
            rng = rngs[rank]
            torch.set_rng_state(rng['cpu'])
            torch.cuda.set_rng_state(rng['cuda'], device)
            random.setstate(rng['python'])
    if args.compile:
        for backbone in (model.net, model.teacher_net):
            if backbone is not None:
                for block in backbone.blocks:
                    block.forward = torch.compile(block.forward)
                backbone.final_layer.forward = torch.compile(backbone.final_layer.forward)
    config = {k: str(v) if isinstance(v, Path) else v for k, v in vars(args).items()}
    config.update(model='JiT-L/16', image_size=256, classes=1000, global_batch=args.batch_size * world, lr=lr,
                  teacher_decay=model.teacher_decay if model.teacher_net is not None else None)
    args.output_dir.mkdir(parents=True, exist_ok=True)
    if rank == 0:
        (args.output_dir / 'config.json').write_text(json.dumps(config, indent=2) + '\n')
        print(json.dumps(config, indent=2), flush=True)
    for epoch in range(start_epoch, args.epochs):
        model.train()
        sampler.set_epoch(epoch)
        begin = time.time()
        for step, (images, labels) in enumerate(loader):
            fraction = epoch + step / len(loader)
            current_lr = lr * min(1., fraction / args.warmup_epochs) if args.warmup_epochs else lr
            for group in optimizer.param_groups:
                group['lr'] = current_lr
            images, labels = images.to(device, non_blocking=True), labels.to(device, non_blocking=True)
            optimizer.zero_grad(set_to_none=True)
            with torch.autocast('cuda', dtype=torch.bfloat16):
                loss, metrics = wrapped(images, labels)
            if not torch.isfinite(loss):
                raise FloatingPointError(f'Nonfinite loss at epoch {epoch}, step {step}')
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1., error_if_nonfinite=True)
            optimizer.step()
            update_ema(sampling_ema, model.net)
            model.update_teacher()
            if step % args.log_every == 0:
                values = torch.stack([loss.detach(), *metrics.values()]).float()
                if world > 1:
                    dist.all_reduce(values)
                    values /= world
                if rank == 0:
                    record = dict(zip(['loss', *metrics], values.tolist()))
                    record.update(epoch=epoch, step=step, lr=current_lr)
                    print(json.dumps(record), flush=True)
                    with (args.output_dir / 'train.jsonl').open('a') as f:
                        f.write(json.dumps(record) + '\n')
        if (epoch + 1) % args.save_every == 0 or epoch + 1 == args.epochs:
            rng = {'cpu': torch.get_rng_state(), 'cuda': torch.cuda.get_rng_state(device), 'python': random.getstate()}
            rngs = [None] * world
            if world > 1:
                dist.all_gather_object(rngs, rng)
            else:
                rngs = [rng]
            if rank == 0:
                state = {'model': model.state_dict(), 'sampling_ema': sampling_ema.state_dict(),
                    'optimizer': optimizer.state_dict(), 'epoch': epoch, 'config': config, 'rng': rngs}
                target = args.output_dir / 'checkpoint-last.pth'
                temporary = target.with_suffix('.tmp')
                torch.save(state, temporary)
                temporary.replace(target)
            if world > 1:
                dist.barrier()
        if rank == 0:
            print(f'Epoch {epoch + 1} finished in {time.time() - begin:.1f}s', flush=True)
    if world > 1:
        dist.destroy_process_group()


if __name__ == '__main__':
    main(arguments())
