#!/usr/bin/env python3
"""
retrieval_auto.py

Auto-discovers memmap embeddings + paths + clustered metadata on ~/Desktop,
loads them, and runs a retrieval demo (top-K).

Usage:
    python3 retrieval_auto.py

You can also pass optional args (edit below): QUERY (index or path), TOPK.
"""
import os, sys
from pathlib import Path
import numpy as np
import pandas as pd
from PIL import Image
import matplotlib.pyplot as plt

HOME = Path.home()
DESKTOP = HOME / "Desktop"

# ---- User-tweakable defaults ----
DEFAULT_TOPK = 8
# If you want to use a particular query, set QUERY_PARAM to a path string or an index (int).
# Otherwise leave as None to use the first image in the paths file.
QUERY_PARAM = None
TOPK = DEFAULT_TOPK
# ---------------------------------

def find_file_on_desktop(patterns):
    """Search ~/Desktop for first file matching any of patterns (list of substrings)."""
    for root, dirs, files in os.walk(DESKTOP):
        for f in files:
            for pat in patterns:
                if pat in f:
                    return Path(root) / f
    return None

def find_files_on_desktop(pattern):
    hits = []
    for root, dirs, files in os.walk(DESKTOP):
        for f in files:
            if pattern in f:
                hits.append(Path(root) / f)
    return hits

# 1) Discover embeddings memmap and paths file
print("Searching Desktop for embedding files (may take a few seconds)...")
feats_path = find_file_on_desktop(["feats_resnet50", ".memmap"])
paths_path = find_file_on_desktop(["paths_subset", "paths_", ".txt"])
meta_path = find_file_on_desktop(["clustered_metadata", "index_with_tumor_meta", ".csv"])
model_path = find_file_on_desktop(["resnet50_supcon", "resnet50", ".pth"])

print("Discovered:")
print("  memmap:", feats_path)
print("  paths :", paths_path)
print("  meta  :", meta_path)
print("  model :", model_path)

if feats_path is None or paths_path is None:
    print("\nERROR: Could not find required files automatically. Run these commands to locate them:")
    print("  find ~/Desktop -name 'feats_resnet50*.memmap' -or -name 'paths_*.txt' -or -name 'clustered_metadata*.csv'")
    sys.exit(1)

# 2) Load paths to get N
paths = [p.strip() for p in open(paths_path, "r", encoding='utf-8').read().splitlines() if p.strip()]
N = len(paths)
print(f"\nLoaded {N} paths from: {paths_path}")

# 3) Infer embedding dimension from memmap filesize if possible
feats_file_size = feats_path.stat().st_size
if N == 0:
    print("No paths found in paths file.")
    sys.exit(1)

# float32 = 4 bytes per value
if feats_file_size % (N * 4) == 0:
    feat_dim = feats_file_size // (N * 4)
    print(f"Detected memmap size {feats_file_size} bytes -> inferred feat_dim = {feat_dim}")
else:
    # fallback to common dims
    for guess in (2048, 512, 128):
        if feats_file_size == N * guess * 4:
            feat_dim = guess
            break
    else:
        feat_dim = 2048
    print("Could not infer cleanly; using fallback feat_dim =", feat_dim)

# 4) Open memmap (read-only)
try:
    feats_mem = np.memmap(str(feats_path), dtype='float32', mode='r', shape=(N, int(feat_dim)))
except Exception as e:
    print("Failed to open memmap:", e)
    sys.exit(1)

# 5) Load metadata (if found)
meta_df = None
if meta_path is not None:
    try:
        meta_df = pd.read_csv(meta_path)
        print("Loaded metadata rows:", len(meta_df))
    except Exception as e:
        print("Warning: could not load metadata CSV:", e)
else:
    print("Warning: no metadata CSV found.")

# 6) Normalize features for cosine similarity
feats = np.asarray(feats_mem, dtype='float32', order='C')
norms = np.linalg.norm(feats, axis=1, keepdims=True) + 1e-12
feats_norm = feats / norms

# 7) Determine query; if model available we could embed a new image; otherwise use existing index
def is_int_str(s):
    try:
        int(s); return True
    except:
        return False

if QUERY_PARAM is None and len(sys.argv) > 1:
    # allow passing query on command line
    arg = sys.argv[1]
    if is_int_str(arg):
        QUERY_PARAM = int(arg)
    else:
        QUERY_PARAM = arg

if QUERY_PARAM is None:
    query_index = 0
    print("\nNo query provided: using first image (index 0).")
elif isinstance(QUERY_PARAM, int):
    query_index = int(QUERY_PARAM)
    print(f"\nUsing query index: {query_index}")
else:
    # try to resolve path to an index in paths
    qpath = str(QUERY_PARAM)
    # if path is full path, try to match filename
    qname = Path(qpath).name
    matched = [i for i,p in enumerate(paths) if Path(p).name == qname or p == qpath]
    if matched:
        query_index = matched[0]
        print(f"\nResolved query path to index {query_index}: {paths[query_index]}")
    else:
        print("\nProvided query path not found in paths list. Provide an index or a path present in paths file.")
        sys.exit(1)

TOPK = int(TOPK)

# 8) Retrieval by similarity (no model embedding)
def retrieve_by_index(qidx, topk=8, prefer_cluster=False):
    qvec = feats_norm[qidx:qidx+1]  # (1, D)
    sims = (feats_norm @ qvec.T).squeeze()  # (N,)
    sims[qidx] = -np.inf  # exclude self
    idxs = np.argsort(-sims)[:topk]
    return idxs, sims[idxs]

# 9) If metadata has cluster column, we can prefer same-cluster retrieval
cluster_col = None
if meta_df is not None:
    for c in ('cluster','cluster_label'):
        if c in meta_df.columns:
            cluster_col = c
            break

# 10) Show query and top-k images in a figure
def show_results(qidx, ranks, scores):
    print("\nQuery:", paths[qidx])
    if meta_df is not None:
        row = meta_df[meta_df.apply(lambda r: Path(str(r.get('image_path', r.get('image_filename', '')))).name == Path(paths[qidx]).name, axis=1)]
        if not row.empty:
            print("Query metadata (first matching row):")
            print(row.iloc[0].to_dict())

    results = []
    for rank, (i, s) in enumerate(zip(ranks, scores), start=1):
        info = {"rank": rank, "idx": int(i), "sim": float(s), "path": paths[i]}
        if meta_df is not None:
            r = meta_df[meta_df.apply(lambda rr: Path(str(rr.get('image_path', rr.get('image_filename', '')))).name == Path(paths[i]).name, axis=1)]
            if not r.empty:
                info['meta'] = r.iloc[0].to_dict()
        results.append(info)
        print(f"#{rank}: idx={i} sim={s:.4f} path={paths[i]}")
        if 'meta' in info:
            # print a compact selection of attributes if present
            md = info['meta']
            keys = ['tumor_present','tumor_size_bin','laterality','necrosis_present','edema_present','slice_position_bin','cluster']
            present = [f"{k}:{md.get(k)}" for k in keys if k in md]
            if present:
                print("    " + " | ".join(present))

    # Plot grid
    cols = min(6, len(results))
    rows = (len(results) + cols - 1) // cols
    fig = plt.figure(figsize=(3*cols, 3*rows))
    for ix, res in enumerate(results):
        ax = fig.add_subplot(rows, cols, ix+1)
        try:
            im = Image.open(res['path']).convert('L')
        except Exception:
            im = Image.open(res['path']).convert('RGB')
        ax.imshow(im, cmap='gray')
        ax.set_title(f"#{res['rank']} s={res['sim']:.3f}")
        ax.axis('off')
    plt.tight_layout()
    out_png = DESKTOP / f"retrieval_q{qidx}_top{len(results)}.png"
    fig.savefig(out_png, dpi=150)
    print("Saved result grid to:", out_png)
    plt.close()

# 11) Run retrieval (optionally prefer same-cluster)
idxs, scores = retrieve_by_index(query_index, topk=TOPK)
show_results(query_index, idxs, scores)

print("\nDone.")
