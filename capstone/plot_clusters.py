#!/usr/bin/env python3
"""
plot_all_clusters_auto_find.py

Auto-detects the brats_slices_224 folder on your Desktop (handles
'Capstone project' vs 'Capstoneproject ' naming oddities) and then
produces:
 - ALL_CLUSTERS_UMAP_colored_by_cluster_and_size.png
 - UMAP_per_volume_volume_grid.png
 - cluster_counts_by_volume.png  (if cluster cols exist)

Works with the outputs produced by the earlier clustering pipeline:
 - index_with_tumor_meta.csv  (or index_with_tumor_clusters.csv)
 - pipeline_output/clustering/Xp_tumor.npy
"""
import sys
from pathlib import Path
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import umap
import math
import os

# ---------------- Parameters (rarely change) ----------------
DESKTOP = Path.home() / "Desktop"
SEARCH_FOLDER_NAME = "brats_slices_224"
CLUSTER_COLUMN = "cluster_kmeans"   # change to cluster_gmm/cluster_dbscan if you want
UMAP_RANDOM_STATE = 42
TOP_VOLUMES = 6
SIZE_SHAPE_MAP = {"none": "o", "small": "v", "medium": "s", "large": "P"}

# ---------------- Helpers ----------------
def find_brats_folder():
    """
    Search the Desktop for any folder that contains `brats_slices_224`.
    Return the parent path containing that folder.
    """
    candidates = []
    # scan top-level Desktop directories
    for p in DESKTOP.iterdir():
        if not p.is_dir():
            continue
        # look inside each directory for the target folder
        target = p / SEARCH_FOLDER_NAME
        if target.exists() and target.is_dir():
            candidates.append(target)
    # also consider Desktop/SEARCH_FOLDER_NAME directly
    direct = DESKTOP / SEARCH_FOLDER_NAME
    if direct.exists() and direct.is_dir():
        candidates.insert(0, direct)
    if len(candidates) == 0:
        # also check for slightly different names (case-insensitive)
        for p in DESKTOP.iterdir():
            if not p.is_dir():
                continue
            for child in p.iterdir():
                if child.is_dir() and child.name.lower() == SEARCH_FOLDER_NAME.lower():
                    candidates.append(child)
    if not candidates:
        return None
    # prefer directory with pipeline_output/clustering/Xp_tumor.npy if present
    for c in candidates:
        if (c / "pipeline_output" / "clustering" / "Xp_tumor.npy").exists():
            return c
    # else return the first candidate
    return candidates[0]

def load_metadata_and_labels(base_dir):
    clusters_csv = base_dir / "index_with_tumor_clusters.csv"
    meta_csv = base_dir / "index_with_tumor_meta.csv"
    if clusters_csv.exists():
        print("Using clusters CSV:", clusters_csv)
        df = pd.read_csv(clusters_csv)
    elif meta_csv.exists():
        print("Clusters CSV not found; using metadata CSV:", meta_csv)
        df = pd.read_csv(meta_csv)
    else:
        raise FileNotFoundError(f"Neither {clusters_csv} nor {meta_csv} exist in {base_dir}.")
    return df

def find_Xp(base_dir):
    candidate = base_dir / "pipeline_output" / "clustering" / "Xp_tumor.npy"
    if candidate.exists():
        return candidate
    # try alternative pipeline_output location
    alt = base_dir / "pipeline_output" / "Xp_tumor.npy"
    if alt.exists():
        return alt
    raise FileNotFoundError("Xp_tumor.npy not found under pipeline_output/clustering. Run clustering script first.")

def ensure_size_bin_values(df):
    if "tumor_size_bin" not in df.columns:
        df["tumor_size_bin"] = "none"
    df["tumor_size_bin"] = df["tumor_size_bin"].fillna("none").astype(str).str.lower()
    return df

def build_umap(Xp):
    if Xp.shape[1] == 2:
        return Xp
    reducer = umap.UMAP(n_components=2, random_state=UMAP_RANDOM_STATE)
    Z = reducer.fit_transform(Xp)
    return Z

def plot_global_umap(Z, labels, size_bins, out_path):
    plt.figure(figsize=(8,6))
    if labels is not None:
        labs = labels.copy()
        nan_mask = pd.isna(labs)
        unique = [x for x in np.unique(labs[~pd.isna(labs)])]
        cmap = plt.get_cmap("tab10")
        lab_to_idx = {lab: i for i, lab in enumerate(unique)}
        colors = [lab_to_idx[l] if not pd.isna(l) else -1 for l in labs]
        scatter = plt.scatter(Z[:,0], Z[:,1], c=colors, cmap="tab10", s=12, alpha=0.9)
        handles = []
        for lab, idx in lab_to_idx.items():
            handles.append(plt.Line2D([0],[0], marker='o', color='w', markerfacecolor=cmap(idx), markersize=6, label=str(lab)))
        if any(nan_mask):
            handles.append(plt.Line2D([0],[0], marker='o', color='w', markerfacecolor="lightgray", markersize=6, label="NaN"))
        plt.gca().legend(handles=handles, title="Cluster ID", bbox_to_anchor=(1.02, 1), loc="upper left")
    else:
        plt.scatter(Z[:,0], Z[:,1], s=10, alpha=0.8)
    unique_sizes = sorted(size_bins.unique())
    for sz in unique_sizes:
        mask = (size_bins == sz)
        if mask.sum() == 0:
            continue
        marker = SIZE_SHAPE_MAP.get(sz, "o")
        plt.scatter(Z[mask,0], Z[mask,1], marker=marker, s=24, facecolors='none', edgecolors='k', linewidths=0.6, label=str(sz))
    if len(unique_sizes)>0:
        plt.legend(title="tumor_size_bin (marker)", bbox_to_anchor=(1.02, 0.5), loc="center left")
    plt.title("UMAP of tumor slices — colored by cluster, marker by tumor_size_bin")
    plt.tight_layout()
    plt.savefig(out_path, dpi=200)
    plt.close()
    print("Saved global UMAP to:", out_path)

def plot_volume_grids(Z, df_tumor, labels, out_prefix, top_n=6):
    top_vols = df_tumor['volume_id'].value_counts().nlargest(top_n).index.tolist()
    n = len(top_vols)
    cols = min(3, n)
    rows = math.ceil(n / cols)
    fig, axes = plt.subplots(rows, cols, figsize=(cols*4, rows*4), squeeze=False)
    for i, vol in enumerate(top_vols):
        r = i // cols
        c = i % cols
        ax = axes[r][c]
        mask = df_tumor['volume_id'] == vol
        if mask.sum() == 0:
            ax.set_visible(False)
            continue
        ax.scatter(Z[mask,0], Z[mask,1], c=labels[mask] if labels is not None else 'gray', s=6)
        ax.set_title(f"Volume: {vol} ({mask.sum()} slices)")
        ax.set_xticks([]); ax.set_yticks([])
    for j in range(i+1, rows*cols):
        r = j // cols
        c = j % cols
        axes[r][c].axis('off')
    plt.suptitle(f"UMAP per-volume (top {n})")
    plt.tight_layout(rect=[0, 0, 1, 0.96])
    out = out_prefix + "_volume_grid.png"
    plt.savefig(out, dpi=200)
    plt.close()
    print("Saved volume grid UMAP to:", out)

def plot_cluster_counts_by_volume(df_tumor, cluster_col, top_vols, out_path):
    df_counts = df_tumor[df_tumor['volume_id'].isin(top_vols)].groupby(['volume_id', cluster_col]).size().unstack(fill_value=0)
    ax = df_counts.plot(kind='bar', stacked=True, figsize=(8,4), colormap='tab20')
    plt.ylabel("Slices")
    plt.title("Cluster counts per volume (top volumes)")
    plt.tight_layout()
    plt.savefig(out_path, dpi=200)
    plt.close()
    print("Saved cluster counts by volume to:", out_path)

# ---------------- Main ----------------
def main():
    brats_folder = find_brats_folder()
    if brats_folder is None:
        print("Could not find a brats_slices_224 folder under Desktop. Here are Desktop entries for debugging:")
        for p in DESKTOP.iterdir():
            print(" -", p.name)
        raise SystemExit("Please move brats_slices_224 under Desktop or edit SEARCH_FOLDER_NAME and rerun.")
    print("Found brats folder at:", brats_folder)

    df = load_metadata_and_labels(brats_folder)
    df_tumor = df[df.get("tumor_present", 0) == 1].copy().reset_index(drop=True)
    if len(df_tumor) == 0:
        raise SystemExit("No tumor slices found (column 'tumor_present' missing or zeros).")

    if CLUSTER_COLUMN not in df_tumor.columns:
        print(f"Cluster column '{CLUSTER_COLUMN}' not found; points will be colored by tumor_size_bin only.")
        cluster_labels = None
    else:
        cluster_labels = df_tumor[CLUSTER_COLUMN].values

    df_tumor = ensure_size_bin_values(df_tumor)
    size_bins = df_tumor["tumor_size_bin"]

    Xp_path = find_Xp(brats_folder)
    Xp = np.load(Xp_path)
    if Xp.shape[0] != len(df_tumor):
        print("Warning: Xp rows (%d) != tumor rows (%d). Attempting to continue." % (Xp.shape[0], len(df_tumor)))
    Z = build_umap(Xp)

    out_dir = Xp_path.parent
    out_global = out_dir / "ALL_CLUSTERS_UMAP_colored_by_cluster_and_size.png"
    plot_global_umap(Z, cluster_labels, size_bins, out_global)

    top_vols = df_tumor['volume_id'].value_counts().nlargest(TOP_VOLUMES).index.tolist()
    out_grid_prefix = str(out_dir / "UMAP_per_volume")
    plot_volume_grids(Z, df_tumor, cluster_labels if cluster_labels is not None else np.full(len(df_tumor), -1), out_grid_prefix, top_n=TOP_VOLUMES)

    if cluster_labels is not None:
        out_bar = out_dir / "cluster_counts_by_volume.png"
        plot_cluster_counts_by_volume(df_tumor, CLUSTER_COLUMN, top_vols, out_bar)
    else:
        print("Skipping cluster-by-volume bar plot because cluster column not present.")

if __name__ == "__main__":
    main()
