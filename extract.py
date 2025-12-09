#!/usr/bin/env python3
# extract.py — faster subset feature extraction (ResNet50 local weights)
# Put this file in your capstone folder and run:
# /usr/local/bin/python3 "/Users/.../capstone/extract.py"

import os, time, shutil, json
from pathlib import Path
import numpy as np
import pandas as pd
from PIL import Image
from tqdm import tqdm

import torch
import torch.nn as nn
from torch.utils.data import Dataset, DataLoader
from torchvision import transforms, models


def build_dataset_and_paths(IMAGES_DIR: Path, METADATA_CSV: Path):
    df = pd.read_csv(METADATA_CSV)

    # Recover filenames from either image_path or local_path
    if "image_path" in df.columns:
        filenames = df["image_path"].apply(lambda p: Path(str(p)).name)
    elif "local_path" in df.columns:
        filenames = df["local_path"].apply(lambda p: Path(str(p)).name)
    else:
        raise ValueError("Metadata must contain 'image_path' or 'local_path' column.")

    paths = [str(IMAGES_DIR / fn) for fn in filenames]
    return paths, df


class SliceDataset(Dataset):
    def __init__(self, paths, transform, placeholder_size=(192, 192)):
        self.paths = paths
        self.transform = transform
        self.placeholder_size = placeholder_size
        self.bad_paths = []

    def __len__(self):
        return len(self.paths)

    def __getitem__(self, idx):
        p = self.paths[idx]
        try:
            img = Image.open(p).convert("RGB")
        except Exception as e:
            # Log + fallback to blank placeholder to avoid crashing the loader
            if p not in self.bad_paths:
                print(f"[WARN] Cannot open image: {p}. Error: {e}. Using blank image instead.")
                self.bad_paths.append(p)
            img = Image.new("RGB", self.placeholder_size, (0, 0, 0))
        return self.transform(img), p


def run_extraction(
    IMAGES_DIR,
    METADATA_CSV,
    WEIGHTS_PATH,
    OUT_DIR,
    MAX_IMAGES=5000,
    NUM_WORKERS=2,
    IMG_SIZE=(192, 192),
    BATCH_CPU=32,
    BATCH_GPU=128,
):
    # Basic checks
    IMAGES_DIR = Path(IMAGES_DIR)
    METADATA_CSV = Path(METADATA_CSV)
    WEIGHTS_PATH = Path(WEIGHTS_PATH)
    OUT_DIR = Path(OUT_DIR)
    OUT_DIR.mkdir(parents=True, exist_ok=True)

    assert METADATA_CSV.exists(), f"Metadata CSV not found: {METADATA_CSV}"
    assert IMAGES_DIR.exists(), f"Image folder not found: {IMAGES_DIR}"
    assert WEIGHTS_PATH.exists(), f"ResNet50 weights file not found: {WEIGHTS_PATH}"

    paths, df = build_dataset_and_paths(IMAGES_DIR, METADATA_CSV)

    N_full = len(paths)
    print("Total images available:", N_full)

    # limit to subset
    if N_full > MAX_IMAGES:
        print(f"Limiting to first {MAX_IMAGES} images out of {N_full} for faster extraction.")
        paths = paths[:MAX_IMAGES]
    N = len(paths)
    print("Images to be processed in this run:", N)

    # verify existence
    missing = [p for p in paths if not Path(p).exists()]
    if missing:
        print("Example missing files (first 10):")
        for m in missing[:10]:
            print("  ", m)
        raise FileNotFoundError("Some reconstructed image paths do not exist on disk. Fix IMAGES_DIR or metadata.")

    # config
    FEAT_DIM = 2048
    MMAP_FILE = OUT_DIR / "feats_resnet50_subset.memmap"
    PATHS_FILE = OUT_DIR / "paths_subset.txt"
    BAD_IMG_LOG = OUT_DIR / "bad_images_subset.txt"

    # disk check
    req_bytes = N * FEAT_DIM * 4
    free_bytes = shutil.disk_usage(str(OUT_DIR)).free
    print(f"Estimated memmap size: {req_bytes/1e6:.1f} MB, free disk: {free_bytes/1e6:.1f} MB")
    if free_bytes < req_bytes * 1.2:
        print("Warning: low disk space for memmap. Free less than 1.2x required size.")

    # transforms
    transform = transforms.Compose([
        transforms.Resize(IMG_SIZE),
        transforms.ToTensor(),
        transforms.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225]),
    ])

    dataset = SliceDataset(paths, transform, placeholder_size=IMG_SIZE)

    # device + batch selection
    if torch.cuda.is_available():
        device = torch.device("cuda")
    elif torch.backends.mps.is_available():
        device = torch.device("mps")
    else:
        device = torch.device("cpu")
    print("Device:", device)
    BATCH_SIZE = BATCH_GPU if device.type == 'cuda' else BATCH_CPU
    print(f"Using batch size: {BATCH_SIZE} and num_workers: {NUM_WORKERS}")

    # load ResNet50 offline (local file)
    print(f"Loading ResNet50 weights from: {WEIGHTS_PATH}")
    backbone = models.resnet50(weights=None)
    state_dict = torch.load(str(WEIGHTS_PATH), map_location="cpu")
    backbone.load_state_dict(state_dict)
    backbone.fc = nn.Identity()
    backbone = backbone.to(device).eval()
    print("Successfully loaded local ResNet50 weights.")

    # memmap (fresh)
    if MMAP_FILE.exists():
        print(f"[INFO] Existing memmap found at {MMAP_FILE}, it will be overwritten.")
    feats = np.memmap(str(MMAP_FILE), dtype='float32', mode='w+', shape=(N, FEAT_DIM))

    # dataloader
    loader = DataLoader(
        dataset,
        batch_size=BATCH_SIZE,
        shuffle=False,
        num_workers=NUM_WORKERS,
        pin_memory=False
    )

    # extraction loop
    processed = 0
    t0 = time.time()
    ctx = torch.inference_mode if hasattr(torch, "inference_mode") else torch.no_grad

    with ctx():
        for batch_idx, (imgs, batch_paths) in enumerate(tqdm(loader, total=int(np.ceil(N / BATCH_SIZE)), desc="Extracting features")):
            imgs = imgs.to(device)
            if device.type == 'cuda':
                # mixed precision only helpful on CUDA
                from torch.cuda.amp import autocast
                with autocast():
                    emb = backbone(imgs).cpu().numpy().astype('float32')
            else:
                emb = backbone(imgs).cpu().numpy().astype('float32')

            start = batch_idx * BATCH_SIZE
            end = start + len(emb)
            feats[start:end, :] = emb
            processed += len(emb)

    feats.flush()
    del feats

    # save paths
    with open(PATHS_FILE, 'w') as fh:
        fh.write("\n".join(paths))

    # save bad images log
    if len(dataset.bad_paths) > 0:
        with open(BAD_IMG_LOG, 'w') as fh:
            fh.write("\n".join(dataset.bad_paths))
        print(f"Bad images logged to {BAD_IMG_LOG}")
    else:
        print("No bad images encountered.")

    print(f"\nDone. Extracted features for {processed} images (subset).")
    print(f"Total time: {time.time() - t0:.1f}s")
    print("Memmap:", MMAP_FILE)
    print("Paths file:", PATHS_FILE)


if __name__ == "__main__":
    # === Edit these paths if needed ===
    IMAGES_DIR = "/Users/sowmyaalamuri/Desktop/Capstoneproject /brats_slices_224"
    METADATA_CSV = "/Users/sowmyaalamuri/Desktop/Capstoneproject /brats_slices_224/index_with_tumor_meta.csv"
    WEIGHTS_PATH = str(Path.home() / ".cache/torch/hub/checkpoints/resnet50-0676ba61.pth")
    OUT_DIR = "/Users/sowmyaalamuri/Desktop/Capstoneproject /brats_slices_224/pipeline_output_fast"

    # tuning knobs
    MAX_IMAGES = 5000     # change to 3000 or 8000 as you like
    NUM_WORKERS = 2       # set to 0 if you still hit multiprocessing errors
    IMG_SIZE = (192, 192) # smaller -> faster, but slightly different features
    BATCH_CPU = 32
    BATCH_GPU = 128

    run_extraction(
        IMAGES_DIR=IMAGES_DIR,
        METADATA_CSV=METADATA_CSV,
        WEIGHTS_PATH=WEIGHTS_PATH,
        OUT_DIR=OUT_DIR,
        MAX_IMAGES=MAX_IMAGES,
        NUM_WORKERS=NUM_WORKERS,
        IMG_SIZE=IMG_SIZE,
        BATCH_CPU=BATCH_CPU,
        BATCH_GPU=BATCH_GPU,
    )
