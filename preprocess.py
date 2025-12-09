import os
import glob
import h5py
import numpy as np
import cv2
import pandas as pd
from tqdm import tqdm

DATA_DIR = r"/Users/sowmyaalamuri/Downloads/archive (1)/BraTS2020_training_data/content/data"
OUT_DIR  = r"/Users/sowmyaalamuri/Downloads/brats_slices"
os.makedirs(OUT_DIR, exist_ok=True)
SAVE_NPY = True          # keep float32 normalized arrays for training
SAVE_PNG = True          # for quick visual checks
IMG_SIZE = 224
USE_MODALITIES = (0, 1, 2)  # indices into modality axis

def guess_keys(f):
    keys = list(f.keys())
    low = {k.lower(): k for k in keys}
    # common substrings
    img_subs = ["x", "image", "images", "data", "modality", "volumes", "img", "t1", "t1ce", "t2", "flair"]
    mask_subs = ["y", "mask", "masks", "label", "labels", "seg", "segmentation"]

    img_key = None
    mask_key = None

    for sub in img_subs:
        for k in keys:
            if sub in k.lower():
                img_key = k
                break
        if img_key:
            break

    for sub in mask_subs:
        for k in keys:
            if sub in k.lower():
                mask_key = k
                break
        if mask_key:
            break

    # fallback: pick first numeric dataset if still None
    if img_key is None:
        for k in keys:
            if isinstance(f[k], h5py.Dataset) and f[k].ndim >= 2:
                img_key = k
                break

    if img_key is None:
        raise ValueError(f"Could not find image key. Keys: {keys}")
    if mask_key is None:
        # It's okay to have no mask (treat as empty)
        print(f"Warning: no mask key found in {keys} — continuing with mask=None")
    return img_key, mask_key

def normalize_per_channel(img):
    # img: H x W x C  (float or int)
    img = img.astype(np.float32)
    if img.ndim == 2:
        # single channel
        mn, mx = img.min(), img.max()
        if mx > mn:
            return (img - mn) / (mx - mn)
        else:
            return np.zeros_like(img, dtype=np.float32)
    elif img.ndim == 3:
        out = np.zeros_like(img, dtype=np.float32)
        for c in range(img.shape[-1]):
            ch = img[..., c]
            mn, mx = ch.min(), ch.max()
            if mx > mn:
                out[..., c] = (ch - mn) / (mx - mn)
            else:
                out[..., c] = 0.0
        return out
    else:
        raise ValueError("normalize_per_channel expects 2D or 3D array")

def ensure_mask_2d(mask):
    # returns H x W boolean mask for a slice or None
    if mask is None:
        return None
    arr = np.array(mask)
    if arr.ndim == 2:
        return (arr > 0)
    if arr.ndim == 3:
        # channel last: H x W x C or D x H x W?
        if arr.shape[-1] <= 4 and arr.shape[0] <= 512:
            # likely H x W x C
            return (arr > 0).any(axis=-1)
        else:
            # could be D x H x W
            # caller should supply slice
            return (arr > 0)
    else:
        return (arr > 0).any(axis=-1)

records = []
h5_files = glob.glob(os.path.join(DATA_DIR, "*.h5"))
print("Found", len(h5_files), ".h5 files in", DATA_DIR)

counter = 0
for h5_path in tqdm(h5_files, desc="Files"):
    with h5py.File(h5_path, "r") as f:
        img_key, mask_key = guess_keys(f)
        X = f[img_key]
        Y = f[mask_key] if (mask_key is not None and mask_key in f) else None

        # Interpret X: could be (H,W,C), (D,H,W,C), (C,D,H,W), (C,H,W)
        xshape = X.shape
        # Convert HDF5 dataset to numpy only when slicing
        # Heuristics to detect channel-last 3D volume (D,H,W,C) or channel-first (C,D,H,W)
        if X.ndim == 3:
            # likely H, W, C or D, H, W
            arr = X[...]
            if arr.shape[-1] <= 4:  # probably H,W,C
                volume = False
                slices = [arr]  # single 2D
            else:
                # treat as volume D, H, W (no channels)
                volume = True
                vol = arr  # D, H, W
                slices = [vol[i, ...] for i in range(vol.shape[0])]
        elif X.ndim == 4:
            # possibilities: (H,W,C,D) weird, (D,H,W,C) channel-last, (C,D,H,W) channel-first
            arr0 = X[...]
            if arr0.shape[-1] <= 4:
                # assume (D, H, W, C) or (H,W,C,D) — find the depth axis
                if arr0.shape[0] <= 8 and arr0.shape[-1] <= 4:
                    # likely D,H,W,C
                    volume = True
                    vol = arr0  # D,H,W,C
                    slices = [vol[i, ...] for i in range(vol.shape[0])]
                else:
                    # assume H,W,C,D unlikely; fallback to first slice
                    volume = True
                    vol = arr0
                    slices = [vol[i, ...] for i in range(vol.shape[0])]
            else:
                # assume channel-first C,D,H,W -> convert to D,H,W,C
                volume = True
                vol_cf = arr0  # C, D, H, W
                vol = np.transpose(vol_cf, (1,2,3,0))  # D,H,W,C
                slices = [vol[i, ...] for i in range(vol.shape[0])]
        else:
            # fallback: load everything and treat as single item
            arr = X[...]
            if arr.ndim == 2:
                slices = [arr]
                volume = False
            else:
                # try to flatten to slices along first axis
                slices = [arr[i] for i in range(arr.shape[0])]
                volume = True

        # handle mask similarly (but don't load full mask until needed)
        mask_arr = None
        if Y is not None:
            mask_arr = Y[...]
            # convert mask to D,H,W,C if needed same logic as above will be used per-slice

        # iterate through slices
        for s_idx, slice_item in enumerate(slices):
            # slice_item expected H x W x C  or H x W
            arr = np.array(slice_item)
            # if arr is H x W and there's no channel dimension, make it H x W x 1
            if arr.ndim == 2:
                arr = arr[..., None]

            # pick modalities (if available)
            C = arr.shape[-1]
            ch_indices = list(USE_MODALITIES)
            # clamp indices
            ch_indices = [i for i in ch_indices if i < C]
            if len(ch_indices) == 0:
                # repeat single channel
                img_ch = np.repeat(arr[..., 0:1], 3, axis=-1)
            else:
                # if arr has fewer than requested channels, pick as many as present and repeat last
                if len(ch_indices) < 3:
                    chosen = [arr[..., i] for i in ch_indices]
                    while len(chosen) < 3:
                        chosen.append(arr[..., ch_indices[-1]])
                    img_ch = np.stack(chosen[:3], axis=-1)
                else:
                    img_ch = arr[..., ch_indices[:3]]

            # mask for this slice
            slice_mask = None
            if mask_arr is not None:
                ma = np.array(mask_arr)
                if ma.ndim == 2:
                    slice_mask = (ma > 0)
                elif ma.ndim == 3:
                    # try D,H,W or H,W,C
                    if ma.shape[0] == len(slices):  # D,H,W  or D,H,W?
                        m2 = ma[s_idx, ...]
                        if m2.ndim == 2:
                            slice_mask = (m2 > 0)
                        else:
                            slice_mask = (m2 > 0).any(axis=-1)
                    elif ma.shape[-1] <= 4 and ma.shape[-1] == img_ch.shape[-1]:
                        # H,W,C
                        slice_mask = (ma > 0).any(axis=-1)
                    else:
                        # try H,W,C
                        slice_mask = (ma > 0).any(axis=-1)
                elif ma.ndim == 4:
                    # D,H,W,C
                    m2 = ma[s_idx, ...]
                    slice_mask = (m2 > 0).any(axis=-1)
                else:
                    slice_mask = (ma > 0).any(axis=-1)

            # tumour check
            if slice_mask is None or slice_mask.sum() == 0:
                # skip non-tumour slice
                continue

            # normalize per channel
            img_norm = normalize_per_channel(img_ch)  # H x W x 3 float32 in [0,1]

            # resize
            h, w = img_norm.shape[:2]
            img_resized = cv2.resize(img_norm, (IMG_SIZE, IMG_SIZE), interpolation=cv2.INTER_LINEAR)

            # save npy if requested (recommended for training)
            base = f"slice_{counter:06d}"
            if SAVE_NPY:
                npy_path = os.path.join(OUT_DIR, base + ".npy")
                # save float32 normalized array (C last)
                np.save(npy_path, img_resized.astype(np.float32))

            if SAVE_PNG:
                img_uint8 = (img_resized * 255).astype(np.uint8)
                png_path = os.path.join(OUT_DIR, base + ".png")
                # cv2.imwrite writes BGR by default; we won't change ordering here
                cv2.imwrite(png_path, img_uint8)

            records.append({
                "image_id": base,
                "image_path_png": png_path if SAVE_PNG else "",
                "image_path_npy": npy_path if SAVE_NPY else "",
                "h5_file": os.path.basename(h5_path),
                "slice_index": int(s_idx),
                "label": 1,
                "orig_shape": str(arr.shape),
                "modalities_used": str(ch_indices),
                "per_channel_min": str([float(np.min(img_ch[..., i])) for i in range(img_ch.shape[-1])]),
                "per_channel_max": str([float(np.max(img_ch[..., i])) for i in range(img_ch.shape[-1])])
            })

            counter += 1

# save csv
df = pd.DataFrame(records)
csv_path = os.path.join(OUT_DIR, "index.csv")
df.to_csv(csv_path, index=False)
print(f"Saved {len(df)} tumour slices to {OUT_DIR}")
print("Index CSV:", csv_path)
