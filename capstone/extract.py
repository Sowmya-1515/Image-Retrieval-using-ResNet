# ✅ Feature extraction using ONLY metadata file (index_with_tumor_meta.csv)
import os, json, time, shutil
from pathlib import Path
import numpy as np
import pandas as pd
from PIL import Image, UnidentifiedImageError
from tqdm import tqdm

import torch, torch.nn as nn
from torch.utils.data import Dataset, DataLoader
from torchvision import transforms, models

# ---------- USER PATHS ----------
METADATA_CSV = Path(r"/Users/sowmyaalamuri/Desktop/Capstone project/brats_slices_224/index_with_tumor_meta.csv")
OUT_DIR = METADATA_CSV.parent / "pipeline_output"
OUT_DIR.mkdir(parents=True, exist_ok=True)

# ---------- CONFIG ----------
USE_MIXED_PRECISION = True   # only effective if CUDA available
DEFAULT_BATCH_CPU = 32
DEFAULT_BATCH_GPU = 128
NUM_WORKERS = 0              # safer on macOS; change to 4 if needed

FEAT_DIM = 2048
MMAP_FILE = OUT_DIR / "feats_resnet50_full.memmap"
CKPT_FILE = OUT_DIR / "feats_extract_ckpt.json"
PATHS_FILE = OUT_DIR / "paths_full.txt"
BAD_IMG_LOG = OUT_DIR / "bad_images.txt"

# ---------- Basic checks ----------
assert METADATA_CSV.exists(), f"Metadata CSV not found: {METADATA_CSV}"

df = pd.read_csv(METADATA_CSV)

# We ONLY use paths from the metadata file now
# Prefer 'image_path' if available, else 'local_path', else error.
if "image_path" in df.columns:
    paths = df["image_path"].astype(str).tolist()
elif "local_path" in df.columns:
    paths = df["local_path"].astype(str).tolist()
else:
    raise ValueError("Metadata file must contain 'image_path' or 'local_path' column.")

# Check files exist
missing = [p for p in paths if not Path(p).exists()]
if missing:
    print("Example missing files (first 10):", missing[:10])
    raise FileNotFoundError("Some image paths in metadata do not exist on disk. Fix metadata paths.")

N = len(paths)
print("Total images:", N)

# quick disk-space check (approx)
req_bytes = N * FEAT_DIM * 4
free_bytes = shutil.disk_usage(str(OUT_DIR)).free
print(f"Estimated memmap size: {req_bytes/1e6:.1f} MB, free disk: {free_bytes/1e6:.1f} MB")
if free_bytes < req_bytes * 1.2:
    print("Warning: low disk space for memmap. Free less than 1.2x required size.")

# ---------- Transforms & Dataset ----------
transform = transforms.Compose([
    transforms.Resize((224, 224)),
    transforms.ToTensor(),
    transforms.Normalize([0.5, 0.5, 0.5], [0.5, 0.5, 0.5])
])

class SliceDataset(Dataset):
    def __init__(self, paths, transform):
        self.paths = paths
        self.transform = transform
    def __len__(self):
        return len(self.paths)
    def __getitem__(self, idx):
        p = self.paths[idx]
        try:
            img = Image.open(p).convert('RGB')
        except (UnidentifiedImageError, OSError) as e:
            raise RuntimeError(f"Cannot open image: {p}. Error: {e}")
        return self.transform(img), p

dataset = SliceDataset(paths, transform)

# ---------- Model setup ----------
device = torch.device("cuda" if torch.cuda.is_available() else "mps" if torch.backends.mps.is_available() else "cpu")
print("Device:", device)
batch_auto = DEFAULT_BATCH_GPU if device.type == 'cuda' else DEFAULT_BATCH_CPU
print(f"Suggested BATCH_SIZE for this device: {batch_auto}")

try:
    weights = models.ResNet50_Weights.DEFAULT
    backbone = models.resnet50(weights=weights)
except Exception:
    backbone = models.resnet50(pretrained=True)

backbone.fc = nn.Identity()
backbone = backbone.to(device).eval()

# ---------- Memmap & checkpoint ----------
if MMAP_FILE.exists() and CKPT_FILE.exists():
    ck = json.load(open(CKPT_FILE, 'r'))
    start_idx = int(ck.get('next_idx', 0))
    feats = np.memmap(str(MMAP_FILE), dtype='float32', mode='r+', shape=(N, FEAT_DIM))
    print("Resuming extraction from idx", start_idx)
else:
    feats = np.memmap(str(MMAP_FILE), dtype='float32', mode='w+', shape=(N, FEAT_DIM))
    start_idx = 0
    json.dump({'next_idx': start_idx}, open(CKPT_FILE, 'w'))
    print("Starting fresh extraction. Memmap created.")

# ---------- DataLoader ----------
BATCH_SIZE = batch_auto
loader = DataLoader(
    dataset,
    batch_size=BATCH_SIZE,
    shuffle=False,
    num_workers=NUM_WORKERS,
    pin_memory=(device.type == 'cuda')
)

# ---------- Extraction loop ----------
processed = 0
bad_images = []
t0 = time.time()

ctx = torch.inference_mode if hasattr(torch, "inference_mode") else torch.no_grad

with ctx():
    for batch_idx, (imgs, batch_paths) in enumerate(
        tqdm(loader, total=int(np.ceil(N / BATCH_SIZE)), desc="Extracting features")
    ):
        abs_idx = batch_idx * BATCH_SIZE

        # skip fully-processed batches
        if abs_idx + len(batch_paths) <= start_idx:
            continue

        # partial-batch handling if resuming mid-batch
        if abs_idx < start_idx:
            offset = start_idx - abs_idx
            imgs = imgs[offset:]
            batch_paths = batch_paths[offset:]
            abs_idx = start_idx

        try:
            imgs = imgs.to(device)
            if device.type == 'cuda' and USE_MIXED_PRECISION:
                from torch.cuda.amp import autocast
                with autocast():
                    emb = backbone(imgs).cpu().numpy().astype('float32')
            else:
                emb = backbone(imgs).cpu().numpy().astype('float32')
        except Exception as e:
            print("Batch forward error:", e, "— retrying per-image to isolate bad files.")
            # Per-image fallback
            for i, p in enumerate(batch_paths):
                global_idx = abs_idx + i
                try:
                    single_img, _ = dataset[global_idx]
                    single_img = single_img.unsqueeze(0).to(device)
                    if device.type == 'cuda' and USE_MIXED_PRECISION:
                        from torch.cuda.amp import autocast
                        with autocast():
                            evec = backbone(single_img).cpu().numpy().astype('float32')
                    else:
                        evec = backbone(single_img).cpu().numpy().astype('float32')
                    feats[global_idx:global_idx+1, :] = evec
                    processed += 1
                except Exception as e2:
                    bad_images.append(p)
                    print("Bad image skipped:", p, e2)
            next_idx = abs_idx + len(batch_paths)
            json.dump({'next_idx': int(next_idx)}, open(CKPT_FILE, 'w'))
            continue

        # write embeddings
        feats[abs_idx:abs_idx + len(emb), :] = emb
        next_idx = abs_idx + len(emb)
        json.dump({'next_idx': int(next_idx)}, open(CKPT_FILE, 'w'))
        processed += len(emb)

# flush + finalize
feats.flush()
del feats

json.dump({'next_idx': int(N)}, open(CKPT_FILE, 'w'))

with open(PATHS_FILE, 'w') as fh:
    fh.write("\n".join(paths))

if bad_images:
    with open(BAD_IMG_LOG, 'w') as fh:
        fh.write("\n".join(bad_images))
    print("Bad images logged:", BAD_IMG_LOG)

print(f"\nDone. Extracted features for {processed} images (skipped {len(bad_images)} bad images).")
print(f"Total time: {time.time() - t0:.1f}s")
print("Memmap:", MMAP_FILE)
