"""Download ImageNet-1k val (~6 GB) and organize into ImageFolder layout.

Two backends; auto-selects based on what's available:

  1. **HuggingFace datasets** (default): downloads via the `imagenet-1k`
     dataset. Robust CDN. One-time setup: `huggingface-cli login` AND
     accept the license at https://huggingface.co/datasets/imagenet-1k

  2. **Local tar** (`--tar_path /path/to/ILSVRC2012_img_val.tar`): if you
     already have the tar from anywhere — academic torrent, internal mirror,
     scp from another machine — point at it and the script will only do
     extract + organize.

After this runs, main_jit.py with --online_probe picks up real val
automatically (the existing fallback to train held-out is bypassed).

Usage:
    # HuggingFace (default; needs HF login)
    python prepare_imagenet_val.py --data_path imagenet/

    # Local tar (any source)
    python prepare_imagenet_val.py --data_path imagenet/ \\
        --tar_path /some/where/ILSVRC2012_img_val.tar
"""

import argparse
import os
import shutil
import sys
import tarfile
import tempfile
import time


def main():
    p = argparse.ArgumentParser()
    p.add_argument('--data_path', default='imagenet/',
                   help='Path containing train/; val/ will be created here.')
    p.add_argument('--tar_path', default=None,
                   help='If set, skip HF download and use this local tar.')
    p.add_argument('--labels_path', default=None,
                   help='Only with --tar_path: 50K-line wnid-per-line label file.')
    p.add_argument('--hf_cache_dir', default=None,
                   help='Override HF cache (point to scratch if home is small).')
    p.add_argument('--jpeg_quality', type=int, default=95,
                   help='Only used for the HF path (re-encode PIL -> JPEG).')
    p.add_argument('--num_workers', type=int, default=8,
                   help='HF-path parallel save threads.')
    p.add_argument('--no_train', action='store_true',
                   help='No train/ tree: take the class list from HF classes.py, which must be in '
                        'sorted wnid order so that ImageFolder indices match those of train/.')
    p.add_argument('--force', action='store_true',
                   help='Re-extract even if val/ already has 40K+ images.')
    args = p.parse_args()

    train_dir = os.path.join(args.data_path, 'train')
    val_dir = os.path.join(args.data_path, 'val')
    if args.no_train:
        if args.tar_path:
            sys.exit("[prep] --no_train is only supported with the HuggingFace backend")
        wnids = None
    else:
        if not os.path.isdir(train_dir):
            sys.exit(f"[prep] train dir not found: {train_dir}")
        wnids = sorted(d for d in os.listdir(train_dir)
                       if os.path.isdir(os.path.join(train_dir, d)))
        if len(wnids) != 1000:
            sys.exit(f"[prep] expected 1000 train class folders, found {len(wnids)} at {train_dir}")
        print(f"[prep] {len(wnids)} train classes detected")

    if not args.force and _count_images(val_dir) >= 40000:
        print(f"[prep] val/ already populated; skipping (use --force to re-extract)")
        return

    # If val/ exists but is broken (folders without enough images), wipe it so
    # we start clean. Otherwise a half-finished prep leaves 1000 empty wnid
    # dirs that fool downstream "isdir(val)" checks into thinking val is ready.
    if os.path.isdir(val_dir):
        existing = _count_images(val_dir)
        print(f"[prep] val/ exists but only has {existing} images; wiping for clean retry")
        import shutil
        shutil.rmtree(val_dir)

    os.makedirs(val_dir, exist_ok=True)
    for wnid in wnids or []:
        os.makedirs(os.path.join(val_dir, wnid), exist_ok=True)

    try:
        if args.tar_path:
            _from_tar(args.tar_path, args.labels_path, val_dir, wnids)
        else:
            _from_huggingface(val_dir, wnids, args)
    except BaseException:
        # On any failure (HF error, crash, Ctrl-C), nuke the empty skeleton so
        # a later run correctly sees "no val" and retries — instead
        # of seeing 1000 empty dirs and skipping prep.
        if _count_images(val_dir) < 40000:
            print(f"[prep] prep failed; cleaning up partial val/ to avoid stale skeleton")
            import shutil
            shutil.rmtree(val_dir, ignore_errors=True)
        raise

    final = _count_images(val_dir)
    print(f"[prep] done: {final} images across {len(os.listdir(val_dir))} classes in {val_dir}")
    if final < 40000:
        sys.exit(f"[prep] expected ~50K val images but got {final}")


# ----------------------------------------------------------------------------
# Backend 1: HuggingFace datasets
# ----------------------------------------------------------------------------

def _load_canonical_wnids(hf_cache=None):
    """Try to load the canonical (wnid, text_label) mapping from the HF
    ILSVRC/imagenet-1k dataset's `classes.py`. Returns the wnid list in the
    order HF label indices expect (index 0 = first key).

    Searches both the old loading-script path AND the new dataset-repo
    snapshot path (under .../datasets--ILSVRC--imagenet-1k/snapshots/*/classes.py).
    Returns None if not found.
    """
    import glob
    import importlib.util

    candidate_roots = [
        hf_cache,
        os.environ.get('HF_HOME', ''),
        os.environ.get('HF_DATASETS_CACHE', ''),
        os.path.expanduser('~/.cache/huggingface'),
    ]
    seen = set()
    patterns = [
        # Newer dataset-repo snapshot (parquet-format dataset)
        '*/datasets--ILSVRC--imagenet-1k/snapshots/*/classes.py',
        '*/datasets--imagenet-1k/snapshots/*/classes.py',
        # Older loading-script style
        'modules/datasets_modules/datasets/imagenet-1k/*/classes.py',
    ]
    for root in candidate_roots:
        if not root or root in seen:
            continue
        seen.add(root)
        # Search both at root level and one dir up
        for base in [root, os.path.dirname(root.rstrip('/'))]:
            for pat in patterns:
                for path in glob.glob(os.path.join(base, pat)):
                    try:
                        spec = importlib.util.spec_from_file_location("imagenet_classes", path)
                        mod = importlib.util.module_from_spec(spec)
                        spec.loader.exec_module(mod)
                        wnids = list(mod.IMAGENET2012_CLASSES.keys())
                        if len(wnids) == 1000 and all(w.startswith('n') for w in wnids):
                            print(f"[prep] loaded canonical wnid order from {path}")
                            return wnids
                    except Exception:
                        continue
    return None


def _from_huggingface(val_dir, wnids, args):
    try:
        from datasets import load_dataset
        from huggingface_hub import snapshot_download
    except ImportError:
        sys.exit("[prep] missing dependency: pip install datasets huggingface_hub")
    if args.hf_cache_dir:
        os.environ['HF_DATASETS_CACHE'] = args.hf_cache_dir
        os.makedirs(args.hf_cache_dir, exist_ok=True)
        print(f"[prep] HF cache -> {args.hf_cache_dir}")

    # IMPORTANT: load_dataset("imagenet-1k", split="validation") in newer datasets
    # versions still resolves ALL splits (294 train shards + 28 val shards = ~150 GB)
    # before filtering. Use snapshot_download with allow_patterns to fetch ONLY the
    # 28 val parquet shards (~6 GB), then load them as a local parquet dataset.
    print("[prep] downloading ONLY val parquet shards from HuggingFace (~6 GB)...")
    print("[prep] one-time setup: `huggingface-cli login` + accept license at")
    print("[prep]   https://huggingface.co/datasets/imagenet-1k")
    t0 = time.time()
    try:
        local_repo = snapshot_download(
            repo_id="ILSVRC/imagenet-1k",
            repo_type="dataset",
            allow_patterns=["data/val*.parquet", "data/validation*.parquet", "classes.py"],
            cache_dir=args.hf_cache_dir,
            token=os.environ.get('HF_TOKEN') or os.environ.get('HUGGING_FACE_HUB_TOKEN'),
        )
    except Exception as e:
        # Fallback: some users might still have the old `imagenet-1k` repo id cached
        try:
            local_repo = snapshot_download(
                repo_id="imagenet-1k",
                repo_type="dataset",
                allow_patterns=["data/val*.parquet", "data/validation*.parquet", "classes.py"],
                cache_dir=args.hf_cache_dir,
                token=os.environ.get('HF_TOKEN') or os.environ.get('HUGGING_FACE_HUB_TOKEN'),
            )
        except Exception as e2:
            sys.exit(
                f"[prep] HF download failed: {e}\n"
                f"[prep] fallback also failed: {e2}\n"
                "[prep] Fix: ensure HF_TOKEN env var is set with imagenet-1k license accepted at\n"
                "[prep]      https://huggingface.co/datasets/imagenet-1k"
            )
    import glob
    # Match both common naming conventions for the validation split shards.
    val_parquets = sorted(
        glob.glob(os.path.join(local_repo, "data", "val-*.parquet"))
        + glob.glob(os.path.join(local_repo, "data", "validation-*.parquet"))
        + glob.glob(os.path.join(local_repo, "data", "val_*.parquet"))
    )
    if not val_parquets:
        # Diagnostic: list what IS in data/ so the user can see the actual file names.
        data_dir = os.path.join(local_repo, "data")
        listing = sorted(os.listdir(data_dir))[:10] if os.path.isdir(data_dir) else []
        sys.exit(
            f"[prep] no val parquet files found under {data_dir}/\n"
            f"[prep] data/ contents (first 10): {listing}"
        )
    print(f"[prep] snapshot at {local_repo}")
    print(f"[prep] {len(val_parquets)} val parquet shards ({time.time()-t0:.0f}s)")

    # Load purely local parquet — no further network calls.
    t0 = time.time()
    ds = load_dataset("parquet", data_files=val_parquets, split="train")
    print(f"[prep] loaded {len(ds)} val images ({time.time()-t0:.0f}s)")

    # Resolve the canonical int->wnid mapping. Authoritative source: HF's own
    # `classes.py` (ILSVRC/imagenet-1k repo) — its IMAGENET2012_CLASSES dict
    # defines the exact wnid order that HF label indices refer to. If we can
    # find it in the cache, we use it directly. Otherwise we fall back to the
    # convention (alphabetical wnid sort) with a warning.
    canonical_wnids = _load_canonical_wnids(hf_cache=args.hf_cache_dir)
    if canonical_wnids is None and os.path.isfile(os.path.join(local_repo, 'classes.py')):
        import importlib.util
        spec = importlib.util.spec_from_file_location(
            "imagenet_classes", os.path.join(local_repo, 'classes.py'))
        mod = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(mod)
        canonical_wnids = list(mod.IMAGENET2012_CLASSES.keys())
        print(f"[prep] loaded canonical wnid order from {local_repo}/classes.py")
    if wnids is None:
        # --no_train: classes.py is the only class list, and ImageFolder sorts folder names, so
        # the val indices equal the train indices only if classes.py is already sorted.
        if canonical_wnids is None:
            sys.exit("[prep] FATAL: --no_train needs classes.py from the HF snapshot; not found")
        if canonical_wnids != sorted(canonical_wnids):
            sys.exit("[prep] FATAL: classes.py is not in sorted wnid order; val indices would "
                     "differ from train indices")
        wnids = canonical_wnids
        for wnid in wnids:
            os.makedirs(os.path.join(val_dir, wnid), exist_ok=True)
        print("[prep] --no_train: 1000 classes from classes.py (sorted order verified)")
    if canonical_wnids is None:
        print("[prep] WARNING: classes.py not found in HF cache;")
        print("[prep]          falling back to alphabetical wnid sort assumption")
        canonical_wnids = wnids
    # Cross-check: every canonical wnid must exist in train.
    missing_in_train = set(canonical_wnids) - set(wnids)
    if missing_in_train:
        sys.exit(f"[prep] FATAL: {len(missing_in_train)} canonical wnids missing from "
                 f"train/ (first 5: {sorted(missing_in_train)[:5]})")
    # Also sanity-check against HF's class label names.
    try:
        class_names = ds.features['label'].names
    except Exception:
        class_names = None
    if class_names is not None and len(class_names) == len(canonical_wnids):
        print(f"[prep] mapping (first 3 / last 3 of 1000):")
        for i in list(range(3)) + list(range(997, 1000)):
            print(f"[prep]   label {i:3d} → {canonical_wnids[i]} ({class_names[i][:40]!r})")
        # Hard check: the canonical mapping must be self-consistent.
        # 'tench' should be at label 0, 'toilet' at label 999.
        if 'tench' not in class_names[0].lower() or 'toilet' not in class_names[999].lower():
            sys.exit(
                "[prep] FATAL: HF label names don't match canonical ImageNet ordering.\n"
                f"[prep]   label 0   = '{class_names[0]}' (expected 'tench...')\n"
                f"[prep]   label 999 = '{class_names[999]}' (expected 'toilet...')"
            )
        print("[prep] canonical mapping verified ✓")

    from concurrent.futures import ThreadPoolExecutor

    def _save(i_ex):
        i, ex = i_ex
        img = ex['image']
        wnid = canonical_wnids[ex['label']]
        out = os.path.join(val_dir, wnid, f"val_{i:08d}.JPEG")
        if img.mode != 'RGB':
            img = img.convert('RGB')
        img.save(out, 'JPEG', quality=args.jpeg_quality)

    t0 = time.time()
    if args.num_workers <= 1:
        for i in range(len(ds)):
            _save((i, ds[i]))
            if (i + 1) % 5000 == 0:
                print(f"[prep]  {i+1}/{len(ds)} ({time.time()-t0:.0f}s)")
    else:
        with ThreadPoolExecutor(max_workers=args.num_workers) as pool:
            for i, _ in enumerate(pool.map(_save, ((i, ds[i]) for i in range(len(ds))),
                                           chunksize=64)):
                if (i + 1) % 5000 == 0:
                    print(f"[prep]  {i+1}/{len(ds)} ({time.time()-t0:.0f}s)")


# ----------------------------------------------------------------------------
# Backend 2: local tar (any source)
# ----------------------------------------------------------------------------

def _from_tar(tar_path, labels_path, val_dir, wnids):
    if not os.path.exists(tar_path):
        sys.exit(f"[prep] tar not found: {tar_path}")
    if not labels_path or not os.path.exists(labels_path):
        sys.exit(
            f"[prep] --tar_path requires --labels_path pointing at a 50K-line "
            f"wnid-per-line label file.\n"
            f"[prep] Standard source: imagenet_2012_validation_synset_labels.txt "
            f"(in the official ILSVRC2012 devkit, or tensorflow/models repo)."
        )
    val_labels = open(labels_path).read().strip().split('\n')
    if len(val_labels) != 50000:
        sys.exit(f"[prep] expected 50000 val labels, got {len(val_labels)}")
    bad = set(val_labels) - set(wnids)
    if bad:
        sys.exit(f"[prep] {len(bad)} unknown wnids in label file (first 5: {sorted(bad)[:5]})")
    print(f"[prep] {len(val_labels)} val labels OK")

    data_path = os.path.dirname(val_dir.rstrip('/'))
    with tempfile.TemporaryDirectory(dir=data_path, prefix='imagenet_val_tmp_') as tmp_dir:
        print(f"[prep] extracting {tar_path} -> {tmp_dir}")
        t0 = time.time()
        with tarfile.open(tar_path, 'r') as tar:
            tar.extractall(tmp_dir)
        print(f"[prep] extract done ({time.time()-t0:.0f}s); moving into val/<wnid>/")

        t0 = time.time()
        n_moved = 0
        for i, wnid in enumerate(val_labels):
            fname = f"ILSVRC2012_val_{i+1:08d}.JPEG"
            src = os.path.join(tmp_dir, fname)
            dst = os.path.join(val_dir, wnid, fname)
            if not os.path.exists(src):
                print(f"[prep] WARNING: missing {fname}")
                continue
            shutil.move(src, dst)
            n_moved += 1
            if (i + 1) % 5000 == 0:
                print(f"[prep]  {i+1}/50000 ({time.time()-t0:.0f}s)")
        print(f"[prep] moved {n_moved} files in {time.time()-t0:.0f}s")


def _count_images(val_dir):
    if not os.path.isdir(val_dir):
        return 0
    total = 0
    for c in os.listdir(val_dir):
        cdir = os.path.join(val_dir, c)
        if os.path.isdir(cdir):
            total += sum(1 for _ in os.scandir(cdir))
    return total


if __name__ == '__main__':
    main()
