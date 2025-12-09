#!/usr/bin/env python3
"""
cluster_with_labels_and_montages.py

Full pipeline:
 - load embeddings memmap + path list + metadata CSV
 - optional tumor-only filtering
 - Standardize -> UMAP (high-dim) -> HDBSCAN
 - reassign noise to nearest cluster centroid
 - 2D UMAP for visualization
 - label clusters by majority of tumor attributes:
     tumor_size_bin, laterality, necrosis_present, edema_present, (and 'label' if present)
 - save clustered CSV and a white-background cluster plot with text labels
 - create per-cluster montage images (grid of thumbnails)
"""

import argparse
from pathlib import Path
import numpy as np
import pandas as pd
from sklearn.preprocessing import StandardScaler
import umap
import hdbscan
import matplotlib.pyplot as plt
from PIL import Image
import json
import math
import os

# -------- helpers --------
def majority_label(series):
    vc = series.value_counts(dropna=True)
    return None if len(vc) == 0 else str(vc.index[0])

def infer_memmap_shape(memmap_path, feat_dim=2048):
    b = Path(memmap_path).stat().st_size
    # try common dims (fallback to feat_dim)
    for dim in (feat_dim, 2048, 1024, 512, 256, 128):
        if b % (4 * dim) == 0:
            rows = b // (4 * dim)
            return int(rows), int(dim)
    raise RuntimeError("Can't infer memmap shape from bytesize.")

def load_memmap(memmap_path, expected_rows=None, feat_dim=2048):
    rows_infer, dim = infer_memmap_shape(memmap_path, feat_dim)
    rows = rows_infer if expected_rows is None else min(rows_infer, expected_rows)
    arr = np.memmap(str(memmap_path), dtype='float32', mode='r', shape=(rows_infer, dim))
    return np.asarray(arr[:rows]), rows, dim

def make_montage(image_paths, grid_w, grid_h, thumb_size=(128,128), pad=2, bg=(255,255,255)):
    # returns PIL.Image
    w, h = thumb_size
    rows = grid_h
    cols = grid_w
    out = Image.new('RGB', (cols * w + (cols+1)*pad, rows * h + (rows+1)*pad), color=bg)
    i = 0
    for r in range(rows):
        for c in range(cols):
            if i >= len(image_paths):
                break
            try:
                im = Image.open(image_paths[i]).convert('RGB').resize((w,h))
            except Exception as e:
                im = Image.new('RGB', (w,h), color=(200,200,200))
            x = c * w + (c+1)*pad
            y = r * h + (r+1)*pad
            out.paste(im, (x,y))
            i += 1
    return out

# -------- main pipeline --------
def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--memmap", required=True, help="Path to features memmap")
    parser.add_argument("--paths", required=True, help="Path to newline list of image paths used for the memmap (same order)")
    parser.add_argument("--meta", required=True, help="Metadata CSV (index_with_tumor_meta or clustered metadata)")
    parser.add_argument("--outdir", required=True, help="Output folder")
    parser.add_argument("--tumor_only", action="store_true", help="Filter to tumor_present==1 if available")
    parser.add_argument("--umap_neighbors", type=int, default=60)
    parser.add_argument("--umap_components", type=int, default=32)
    parser.add_argument("--umap_min_dist", type=float, default=0.0)
    parser.add_argument("--hdb_min_cluster_size", type=int, default=20)
    parser.add_argument("--hdb_min_samples", type=int, default=5)
    parser.add_argument("--montage_max_per_cluster", type=int, default=25, help="How many thumbnails per cluster montage")
    parser.add_argument("--thumb_size", type=int, default=128)
    parser.add_argument("--random_state", type=int, default=42)
    args = parser.parse_args()

    outdir = Path(args.outdir)
    outdir.mkdir(parents=True, exist_ok=True)

    # load paths
    paths = [p.strip() for p in open(args.paths, 'r', encoding='utf-8').read().splitlines() if p.strip()]
    N = len(paths)
    print(f"Loaded {N} paths from {args.paths}")

    # load memmap
    feats, rows_loaded, dim = load_memmap(args.memmap, expected_rows=N, feat_dim=2048)
    print(f"Loaded embeddings shape: {feats.shape}")

    # load metadata and align by filename
    meta = pd.read_csv(args.meta)
    # compute basename mapping from metadata
    meta['fname'] = meta.apply(lambda r: Path(str(r.get('image_path', r.get('filename', r.get('image_path__dup1',''))))).name, axis=1)
    meta_map = {row['fname']: row for _, row in meta.iterrows()}

    aligned_meta = []
    for p in paths[:feats.shape[0]]:
        fn = Path(p).name
        if fn in meta_map:
            aligned_meta.append(meta_map[fn].to_dict())
        else:
            # fallback: produce minimal record
            aligned_meta.append({"image_path": p, "fname": fn})

    df = pd.DataFrame(aligned_meta)
    df['image_path'] = df['image_path'].fillna(pd.Series(paths[:feats.shape[0]]))
    df = df.reset_index(drop=True)

    # optional tumor-only filter
    if args.tumor_only and 'tumor_present' in df.columns:
        df['tumor_present'] = pd.to_numeric(df['tumor_present'], errors='coerce').fillna(0).astype(int)
        mask = df['tumor_present'] == 1
        print(f"Filtering tumor_only: keep {mask.sum()} of {len(mask)}")
        feats = feats[mask.values]
        df = df[mask.values].reset_index(drop=True)
        paths_filtered = df['image_path'].tolist()
    else:
        paths_filtered = df['image_path'].tolist()

    # standardize
    scaler = StandardScaler()
    feats_std = scaler.fit_transform(feats)

    # UMAP for clustering (high-dim projection)
    print("Running UMAP (cluster embedding)...")
    um = umap.UMAP(
        n_neighbors=args.umap_neighbors,
        n_components=args.umap_components,
        min_dist=args.umap_min_dist,
        metric='euclidean',
        random_state=args.random_state
    )
    emb = um.fit_transform(feats_std)
    print("UMAP embedding for clustering shape:", emb.shape)

    # HDBSCAN clustering
    print("Running HDBSCAN...")
    hclf = hdbscan.HDBSCAN(min_cluster_size=args.hdb_min_cluster_size,
                           min_samples=args.hdb_min_samples,
                           metric='euclidean',
                           cluster_selection_method='eom')
    labels = hclf.fit_predict(emb)
    labels = labels.astype(int)
    n_clusters = len(set(labels)) - (1 if -1 in labels else 0)
    noise_count = int((labels == -1).sum())
    print(f"HDBSCAN => clusters: {n_clusters}  noise: {noise_count}")

    # Reassign noise to nearest cluster centroid (reduces noise)
    if noise_count > 0:
        centroids = {}
        for c in set(labels):
            if c == -1:
                continue
            centroids[c] = emb[labels == c].mean(axis=0)
        cent_keys = sorted(centroids.keys())
        cent_array = np.vstack([centroids[c] for c in cent_keys])
        # assign per-noise point to nearest centroid
        noise_idx = np.where(labels == -1)[0]
        if len(noise_idx) > 0:
            dists = np.linalg.norm(emb[noise_idx, None, :] - cent_array[None, :, :], axis=2)  # (n_noise, n_centroids)
            nearest = np.argmin(dists, axis=1)
            labels[noise_idx] = [cent_keys[i] for i in nearest]
        print("Reassigned noise -> clusters. New unique clusters:", len(set(labels)))

    # 2D UMAP for visualization
    print("Running UMAP 2D for plotting...")
    um2 = umap.UMAP(n_neighbors=40, n_components=2, min_dist=0.0, random_state=args.random_state)
    emb2 = um2.fit_transform(feats_std)
    df['cluster'] = labels
    df['umap0'] = emb2[:,0]
    df['umap1'] = emb2[:,1]

    # Build cluster text labels from majority attributes
    attrs = []
    small_attrs = []
    for cand in ['tumor_size_bin','laterality','necrosis_present','edema_present','label']:
        if cand in df.columns:
            attrs.append(cand)
            small_attrs.append(cand)
    if len(attrs)==0:
        print("No tumor attributes found in metadata to use for labels. Cluster labels will be numeric only.")

    cluster_text = {}
    for c in sorted(df['cluster'].unique()):
        sub = df[df['cluster']==c]
        if len(sub)==0:
            cluster_text[c] = f"{c}"
            continue
        parts = []
        for a in attrs:
            maj = majority_label(sub[a])
            if maj is not None and maj != 'nan':
                parts.append(f"{a.split('_')[0]}:{maj}")
        txt = " | ".join(parts) if parts else str(c)
        cluster_text[c] = txt

    # Save clustered CSV
    out_csv = outdir / "clustered_metadata_with_clusters.csv"
    df.to_csv(out_csv, index=False)
    print("Saved clustered CSV:", out_csv)

    # Plot 2D UMAP with white background & labels at centroids
    plt.style.use('default')
    fig, ax = plt.subplots(figsize=(14,10))
    ax.set_facecolor('white')
    unique = sorted(df['cluster'].unique())
    cmap = plt.get_cmap('tab20')
    for i, c in enumerate(unique):
        sel = df['cluster']==c
        col = cmap(i % 20)
        ax.scatter(df.loc[sel,'umap0'], df.loc[sel,'umap1'], s=10, alpha=0.8, color=col, label=f"cluster {c}")
    # centroid labels
    for c in unique:
        sub = df[df['cluster']==c]
        if len(sub)>0:
            x,y = sub['umap0'].mean(), sub['umap1'].mean()
            txt = cluster_text.get(c, str(c))
            ax.text(x, y, txt, fontsize=9, fontweight='bold', bbox=dict(boxstyle='round,pad=0.2', fc='white', ec='black', alpha=0.7))

    ax.legend(bbox_to_anchor=(1.02,1), loc='upper left', fontsize='small', frameon=True)
    ax.set_title("UMAP + HDBSCAN clusters")
    ax.set_xlabel("UMAP0"); ax.set_ylabel("UMAP1")
    plt.tight_layout()
    png_out = outdir / "umap_hdbscan_clusters_labeled.png"
    plt.savefig(png_out, dpi=200)
    plt.close()
    print("Saved cluster plot:", png_out)

    # Per-cluster montage generation
    montage_dir = outdir / "cluster_montages"
    montage_dir.mkdir(parents=True, exist_ok=True)
    max_per = int(args.montage_max_per_cluster)
    thumb = int(args.thumb_size)
    grid_w = int(math.ceil(math.sqrt(max_per)))
    grid_h = int(math.ceil(max_per / grid_w))
    print(f"Creating montages: up to {max_per} thumbs per cluster (grid {grid_w}x{grid_h})")

    for c in sorted(df['cluster'].unique()):
        sub = df[df['cluster']==c]
        if len(sub)==0:
            continue
        # sample up to max_per images, prefer center-most (closest to centroid)
        centroid = np.array([sub['umap0'].mean(), sub['umap1'].mean()])
        coords = sub[['umap0','umap1']].values
        dists = np.linalg.norm(coords - centroid[None,:], axis=1)
        sub = sub.assign(_dist=dists)
        sub_sorted = sub.sort_values('_dist').head(max_per)
        img_paths = [str(Path(p).expanduser()) for p in sub_sorted['image_path'].tolist()]
        montage = make_montage(img_paths, grid_w, grid_h, thumb_size=(thumb,thumb), pad=2, bg=(255,255,255))
        out_mont = montage_dir / f"cluster_{c}_montage_{len(img_paths)}.png"
        montage.save(out_mont)
    print("Saved montages to:", montage_dir)

    # Save params
    params = {
        "umap_neighbors": args.umap_neighbors,
        "umap_components": args.umap_components,
        "umap_min_dist": args.umap_min_dist,
        "hdb_min_cluster_size": args.hdb_min_cluster_size,
        "hdb_min_samples": args.hdb_min_samples,
        "tumor_only": bool(args.tumor_only),
        "num_rows": int(len(df))
    }
    json.dump(params, open(outdir / "cluster_params.json","w"), indent=2)
    print("Saved params")

    print("Done. Outputs in:", outdir)

if __name__ == "__main__":
    main()

