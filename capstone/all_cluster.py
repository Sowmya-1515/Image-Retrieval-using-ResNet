#!/usr/bin/env python3
"""
cluster_final.py
UMAP + HDBSCAN clustering for BRATS slice embeddings
- White background plots
- Reassigns noise to nearest cluster
- Labels clusters by majority tumor attributes
- Creates zoomed cluster images
- Produces clean UMAP scatter with clusters & labels
"""

import argparse
import numpy as np
import pandas as pd
from pathlib import Path
import matplotlib.pyplot as plt
import umap
import hdbscan
from sklearn.preprocessing import StandardScaler
from sklearn.metrics.pairwise import cosine_distances
import json
import os


# ---------------------- Helpers -------------------------

def load_memmap(memmap_path, n_paths, feat_dim):
    """Infer memmap shape and load."""
    memmap_path = Path(memmap_path)
    bytesize = memmap_path.stat().st_size
    expected = n_paths * feat_dim * 4

    if bytesize != expected:
        print(f"[WARN] memmap size mismatch: expected {expected}, got {bytesize}")
        rows = bytesize // (4 * feat_dim)
    else:
        rows = n_paths

    arr = np.memmap(str(memmap_path), dtype="float32", mode="r", shape=(rows, feat_dim))
    return np.asarray(arr), rows


def majority_label(series):
    """Return most common item."""
    vc = series.value_counts(dropna=True)
    if len(vc) == 0:
        return None
    return vc.index[0]


# ---------------------- Main clustering -------------------------

def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--memmap", required=True)
    parser.add_argument("--paths", required=True)
    parser.add_argument("--meta", required=True)
    parser.add_argument("--outdir", required=True)
    parser.add_argument("--umap_neighbors", type=int, default=30)
    parser.add_argument("--umap_components", type=int, default=32)
    parser.add_argument("--umap_min_dist", type=float, default=0.05)
    parser.add_argument("--hdb_min_cluster_size", type=int, default=30)
    parser.add_argument("--hdb_min_samples", type=int, default=5)
    parser.add_argument("--tumor_only", action="store_true")
    parser.add_argument("--label_attr", type=str, default="tumor_size_bin")
    args = parser.parse_args()

    outdir = Path(args.outdir)
    outdir.mkdir(parents=True, exist_ok=True)

    # ------------------- load paths -------------------
    paths = [l.strip() for l in open(args.paths).read().splitlines() if l.strip()]
    N = len(paths)
    print(f"Loaded {N} paths")

    # ------------------- load memmap -------------------
    FEAT_DIM = 2048
    feats, rows = load_memmap(args.memmap, N, FEAT_DIM)
    feats = feats[:N]
    print("Loaded embeddings:", feats.shape)

    # ------------------- load metadata -------------------
    meta = pd.read_csv(args.meta)
    meta["fname"] = meta["image_path"].apply(lambda p: Path(p).name)
    name_to_row = {row["fname"]: row for _, row in meta.iterrows()}

    aligned = []
    for p in paths:
        fn = Path(p).name
        aligned.append(name_to_row.get(fn, {}))

    df = pd.DataFrame(aligned)
    df["image_path"] = paths

    # ------------------- tumor filter -------------------
    if args.tumor_only and "tumor_present" in df.columns:
        mask = df["tumor_present"] == 1
        feats = feats[mask]
        df = df[mask].reset_index(drop=True)
        paths = df["image_path"].tolist()
        print("Filtered tumor_only:", len(df))

    # ------------------- Standardize -------------------
    scaler = StandardScaler()
    feats_std = scaler.fit_transform(feats)

    # ------------------- UMAP for clustering -------------------
    print("Running UMAP...")
    um = umap.UMAP(
        n_neighbors=args.umap_neighbors,
        n_components=args.umap_components,
        min_dist=args.umap_min_dist,
        metric="euclidean",
        random_state=42
    )
    emb = um.fit_transform(feats_std)
    print("UMAP shape:", emb.shape)

    # ------------------- HDBSCAN -------------------
    print("Running HDBSCAN...")
    clusterer = hdbscan.HDBSCAN(
        min_cluster_size=args.hdb_min_cluster_size,
        min_samples=args.hdb_min_samples,
        metric="euclidean"
    )
    labels = clusterer.fit_predict(emb)

    n_clusters = len(set(labels)) - (1 if -1 in labels else 0)
    noise_count = np.sum(labels == -1)
    print(f"Found {n_clusters} clusters, noise={noise_count}")

    # ------------------- Reassign noise -------------------
    if noise_count > 0:
        print("Reassigning noise...")
        # compute centroids
        centroids = {}
        for c in set(labels):
            if c == -1:
                continue
            centroids[c] = emb[labels == c].mean(axis=0)

        cent_array = np.vstack(list(centroids.values()))
        cent_keys = list(centroids.keys())

        for i, lab in enumerate(labels):
            if lab == -1:
                d = np.linalg.norm(cent_array - emb[i], axis=1)
                labels[i] = cent_keys[np.argmin(d)]

        print("Noise reassigned.")

    # ------------------- 2D UMAP for plotting -------------------
    print("Running 2D UMAP for visualization...")
    um2 = umap.UMAP(n_neighbors=40, min_dist=0.0, n_components=2, random_state=42)
    emb2 = um2.fit_transform(feats_std)

    df["cluster"] = labels
    df["umap1"] = emb2[:, 0]
    df["umap2"] = emb2[:, 1]

    # ------------------- Derive text labels -------------------
    if args.label_attr in df.columns:
        cluster_labels = {}
        for c in sorted(set(labels)):
            sub = df[df["cluster"] == c]
            if len(sub) == 0:
                cluster_labels[c] = ""
            else:
                maj = majority_label(sub[args.label_attr])
                cluster_labels[c] = str(maj)
    else:
        cluster_labels = {c: "" for c in set(labels)}

    # ------------------- Save CSV -------------------
    csv_path = outdir / "clustered_metadata_final.csv"
    df.to_csv(csv_path, index=False)
    print("Saved:", csv_path)

    # ------------------- Plot final cluster scatter -------------------
    print("Plotting cluster scatter...")
    plt.figure(figsize=(14, 10))
    unique = sorted(set(labels))

    # white background
    plt.style.use("default")
    plt.rcParams['figure.facecolor'] = 'white'
    plt.rcParams['axes.facecolor'] = 'white'

    for c in unique:
        sel = df["cluster"] == c
        plt.scatter(df.loc[sel, "umap1"], df.loc[sel, "umap2"], s=10, alpha=0.75, label=f"cluster {c}")

    # label each cluster centroid
    for c in unique:
        sub = df[df["cluster"] == c]
        if len(sub) > 0:
            x, y = sub["umap1"].mean(), sub["umap2"].mean()
            txt = cluster_labels[c]
            plt.text(x, y, f"{c}: {txt}", fontsize=12, weight='bold')

    plt.title("UMAP + HDBSCAN clusters (white background, labeled)")
    plt.xlabel("UMAP1")
    plt.ylabel("UMAP2")
    plt.legend(bbox_to_anchor=(1.05,1), loc="upper left")
    plt.tight_layout()

    png_path = outdir / "umap_hdbscan_clusters_final.png"
    plt.savefig(png_path, dpi=300)
    print("Saved plot:", png_path)

    # ------------------- Save parameters -------------------
    info = {
        "clusters": int(n_clusters),
        "noise_reassigned": int(noise_count),
        "umap_neighbors": args.umap_neighbors,
        "umap_components": args.umap_components,
        "min_cluster_size": args.hdb_min_cluster_size,
        "min_samples": args.hdb_min_samples
    }
    json.dump(info, open(outdir / "cluster_params.json", "w"), indent=2)
    print("Done.")


if __name__ == "__main__":
    main()
