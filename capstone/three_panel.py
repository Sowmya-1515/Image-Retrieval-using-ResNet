#!/usr/bin/env python3
"""
three_panel_umap.py
Produces a 3-panel figure (KMeans | GMM | DBSCAN) UMAP projections of tumor slices.
Usage:
  python3 three_panel_umap.py --base "/Users/you/Desktop/Capstoneproject /brats_slices_224" 
Or pass explicit csv/xp paths with --csv and --xp.
"""
import argparse
from pathlib import Path
import numpy as np
import pandas as pd
import umap
import matplotlib.pyplot as plt
from sklearn.decomposition import PCA
import math

SIZE_SHAPE_MAP = {"none":"o","small":"v","medium":"s","large":"P"}

def find_paths(args):
    if args.csv and args.xp:
        return Path(args.csv), Path(args.xp), Path(args.out_dir)
    base = Path(args.base) if args.base else None
    if base:
        csv = base / "index_with_tumor_clusters.csv"
        if not csv.exists():
            csv = base / "index_with_tumor_meta.csv"
        xp = base / "pipeline_output" / "clustering" / "Xp_tumor.npy"
        outdir = xp.parent
        return csv, xp, outdir
    raise RuntimeError("Provide either --csv/--xp or --base")

def load_data(csv_path, xp_path):
    df = pd.read_csv(csv_path)
    df_tum = df[df.get("tumor_present",0)==1].reset_index(drop=True)
    Xp = np.load(xp_path)
    if Xp.shape[0] != len(df_tum):
        print(f"Warning: Xp rows ({Xp.shape[0]}) != tumor rows ({len(df_tum)}). Proceeding but check alignment.")
    return df_tum, Xp

def to_2d(Xp):
    if Xp.shape[1] == 2:
        return Xp
    reducer = umap.UMAP(n_components=2, random_state=42)
    return reducer.fit_transform(Xp)

def plot_panel(ax, Z, labels, title, size_bins, add_legend=False):
    if labels is None:
        ax.scatter(Z[:,0], Z[:,1], s=8, alpha=0.8)
    else:
        # convert possible nan labels
        labs = labels.copy()
        nan_mask = pd.isna(labs)
        uniq = [x for x in np.unique(labs[~pd.isna(labs)])]
        cmap = plt.get_cmap("tab10")
        lab_to_idx = {lab:i for i,lab in enumerate(uniq)}
        cols = [lab_to_idx[l] if not pd.isna(l) else -1 for l in labs]
        sc = ax.scatter(Z[:,0], Z[:,1], c=cols, cmap="tab10", s=8, alpha=0.85)
        if add_legend:
            handles = [plt.Line2D([0],[0], marker='o', color='w', markerfacecolor=cmap(i), markersize=6, label=str(l)) for l,i in lab_to_idx.items()]
            ax.legend(handles=handles, title="cluster", loc="upper right", fontsize="small")
    # overlay marker shapes for tumor_size_bin
    uniq_sizes = sorted(size_bins.unique())
    for sz in uniq_sizes:
        mask = (size_bins == sz)
        if mask.sum()==0: continue
        marker = SIZE_SHAPE_MAP.get(sz,"o")
        ax.scatter(Z[mask,0], Z[mask,1], marker=marker, facecolors='none', edgecolors='k', s=28, linewidths=0.6)
    ax.set_title(title)
    ax.set_xticks([]); ax.set_yticks([])

def main():
    p = argparse.ArgumentParser()
    p.add_argument("--base", default=None, help="Folder containing brats_slices_224 (or pass base as full path to that folder)")
    p.add_argument("--csv", default=None, help="Explicit CSV path (optional)")
    p.add_argument("--xp", default=None, help="Explicit Xp_tumor.npy path (optional)")
    p.add_argument("--out_dir", default=None, help="Output dir (optional)")
    args = p.parse_args()

    csv_path, xp_path, outdir = find_paths(args)
    if not csv_path.exists():
        raise FileNotFoundError(f"CSV not found: {csv_path}")
    if not xp_path.exists():
        raise FileNotFoundError(f"Xp not found: {xp_path}")

    df_tum, Xp = load_data(csv_path, xp_path)
    Z = to_2d(Xp)
    # get labels arrays for each algorithm if present
    labs_km = df_tum.get("cluster_kmeans").values if "cluster_kmeans" in df_tum.columns else None
    labs_gmm = df_tum.get("cluster_gmm").values if "cluster_gmm" in df_tum.columns else None
    labs_db = df_tum.get("cluster_dbscan").values if "cluster_dbscan" in df_tum.columns else None

    fig, axes = plt.subplots(1,3, figsize=(18,5))
    plot_panel(axes[0], Z, labs_km, "KMeans", df_tum["tumor_size_bin"], add_legend=True)
    plot_panel(axes[1], Z, labs_gmm, "GMM", df_tum["tumor_size_bin"])
    plot_panel(axes[2], Z, labs_db, "DBSCAN", df_tum["tumor_size_bin"])
    plt.suptitle("Three-panel UMAP: KMeans | GMM | DBSCAN")
    plt.tight_layout(rect=[0,0,1,0.96])
    out_file = outdir / "three_panel_umap.png"
    plt.savefig(out_file, dpi=220)
    plt.close()
    print("Saved three-panel UMAP to:", out_file)

if __name__ == "__main__":
    main()
