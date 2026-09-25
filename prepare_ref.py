import os
import argparse
from torchvision import transforms, datasets
from torch.utils.data import DataLoader
from util.crop import center_crop_arr


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--data_path', type=str, required=True,
                        help='Path to ImageNet root directory')
    parser.add_argument('--output_path', type=str, default='imagenet-train-256',
                        help='Folder where transformed images will be saved')
    parser.add_argument('--img_size', type=int, default=256,
                        help='Resolution to center-crop and resize')
    parser.add_argument('--max_images', type=int, default=0,
                        help='Stop after this many images (0 = the whole training set). '
                             'Precision/recall needs real FEATURES rather than the mu/sigma in '
                             'fid_stats/, so it needs a reference FOLDER -- but it does not need '
                             'all 1.28M images, and writing them costs about 250 GB. 50000 matches '
                             'the generated sample count. NOTE: ImageFolder is ordered by class, '
                             'and shuffle=False, so a cap without --stratify takes only the first '
                             'few classes; pass --stratify for a class-balanced reference.')
    parser.add_argument('--stratify', action='store_true',
                        help='With --max_images, take max_images/1000 images per class instead of '
                             'the first max_images of a class-ordered scan. Required for the cap to '
                             'produce a reference set that covers the label distribution.')
    args = parser.parse_args()

    transform_train = transforms.Compose([
        transforms.Lambda(lambda pil_image: center_crop_arr(pil_image, args.img_size)),
        transforms.CenterCrop(args.img_size),
        transforms.ToTensor(),
    ])

    dataset_train = datasets.ImageFolder(
        os.path.join(args.data_path, 'train'),
        transform=transform_train
    )

    # A capped, class-ordered scan would return only the first few classes, which would make
    # precision/recall a statement about those classes rather than about ImageNet. Build an index
    # that takes an equal share from every class instead.
    if args.max_images and args.stratify:
        from collections import defaultdict
        import torch
        by_class = defaultdict(list)
        for idx, (_, lab) in enumerate(dataset_train.samples):
            by_class[lab].append(idx)
        per_class = max(1, args.max_images // len(by_class))
        keep = [i for lab in sorted(by_class) for i in by_class[lab][:per_class]]
        keep = keep[:args.max_images]
        print(f'stratified reference: {per_class} per class x {len(by_class)} classes '
              f'-> {len(keep)} images')
        dataset_train = torch.utils.data.Subset(dataset_train, keep)

    data_loader = DataLoader(
        dataset_train,
        batch_size=256,
        num_workers=32,
        shuffle=False,
        pin_memory=False
    )

    os.makedirs(args.output_path, exist_ok=True)

    to_pil = transforms.ToPILImage()
    global_idx = 0

    from tqdm import tqdm
    stop = False
    for batch_images, batch_labels in tqdm(data_loader):
        if stop:
            break
        for i in range(batch_images.size(0)):
            if args.max_images and global_idx >= args.max_images:
                stop = True
                break
            img_tensor = batch_images[i]

            pil_img = to_pil(img_tensor)
            out_path = os.path.join(
                args.output_path,
                f"transformed_{global_idx:08d}.png"
            )
            pil_img.save(out_path, format='PNG', compress_level=0)
            global_idx += 1

        print(f"Saved batch up to index={global_idx} ...")

    print(f"Finished: wrote {global_idx} images to {args.output_path}")


if __name__ == "__main__":
    main()