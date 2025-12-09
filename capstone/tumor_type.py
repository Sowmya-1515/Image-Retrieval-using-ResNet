#!/usr/bin/env python3
"""
plot_clusters_explicit.py
Usage:
  python3 plot_clusters_explicit.py --csv "<path_to_csv>" --xp "<path_to_Xp_tumor.npy>"

Produces:
 - UMAP_clusters_types_explicit.png
 - UMAP_per_volume_explicit.png
 - cluster_counts_by_volume_explicit.png (if cluster column exists)
"""
import argparse
from pathlib import Path
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import umap
import math

SIZE_SHAPE_MAP = {"none":"o","small":"v","medium":"s","large":"P"}

def type_edge_color(nec, edo):
    if nec and edo: return "purple"
    if nec and not edo: return "red"
    if edo and not nec: return "blue"
    return "gray"

def build_umap(Xp, random_state=42):
    if Xp.shape[1] == 2:
        return Xp
    reducer = umap.UMAP(n_components=2, random_state=random_state)
    return reducer.fit_transform(Xp)

def main():
    p = argparse.ArgumentParser()
    p.add_argument("--csv", required=True)
    p.add_argument("--xp", required=True)
    args = p.parse_args()

    csv_path = Path(args.csv)
    xp_path = Path(args.xp)
    if not csv_path.exists():
        raise FileNotFoundError(f"CSV not found: {csv_path}")
    if not xp_path.exists():
        raise FileNotFoundError(f"Xp file not found: {xp_path}")

    df = pd.read_csv(csv_path)
    df_tum = df[df.get("tumor_present",0)==1].reset_index(drop=True)
    if len(df_tum)==0:
        raise RuntimeError("No tumor slices found (check 'tumor_present').")

    Xp = np.load(xp_path)
    if Xp.shape[0] != len(df_tum):
        print(f"Warning: Xp rows ({Xp.shape[0]}) != tumor rows ({len(df_tum)}). Proceeding but check alignment.")

    Z = build_umap(Xp)

    # cluster column (if present)
    cluster_col = "cluster_kmeans"
    has_cluster = cluster_col in df_tum.columns
    clusters = df_tum[cluster_col].values if has_cluster else None

    # ensure fields
    df_tum["tumor_size_bin"] = df_tum.get("tumor_size_bin","none").fillna("none").astype(str).str.lower()
    df_tum["necrosis_present"] = df_tum.get("necrosis_present",0).astype(int)
    df_tum["edema_present"] = df_tum.get("edema_present",0).astype(int)

    out_dir = xp_path.parent
    # ---- global plot ----
    plt.figure(figsize=(9,7))
    if has_cluster:
        unique = np.unique(clusters[~pd.isna(clusters)])
        cmap = plt.get_cmap("tab10")
        lab_to_idx = {lab: i % 10 for i, lab in enumerate(unique)}
        colors = [lab_to_idx[l] if not pd.isna(l) else -1 for l in clusters]
        plt.scatter(Z[:,0], Z[:,1], c=colors, cmap="tab10", s=28, alpha=0.85)
    else:
        plt.scatter(Z[:,0], Z[:,1], s=28, alpha=0.85, color='gray')

    # overlay shapes and edge colors
    for sz in df_tum["tumor_size_bin"].unique():
        mask = df_tum["tumor_size_bin"] == sz
        if mask.sum() == 0: continue
        marker = SIZE_SHAPE_MAP.get(sz,"o")
        edgecols = [type_edge_color(n,e) for n,e in zip(df_tum.loc[mask,'necrosis_present'], df_tum.loc[mask,'edema_present'])]
        plt.scatter(Z[mask,0], Z[mask,1], facecolors='none', edgecolors=edgecols, marker=marker, s=80, linewidths=0.8)

    plt.title("UMAP of tumor slices — color=cluster, shape=size, edge=type")
    plt.tight_layout()
    out_global = out_dir / "UMAP_clusters_types_explicit.png"
    plt.savefig(out_global, dpi=220)
    plt.close()
    print("Saved:", out_global)

    # ---- per-volume grid (top 6) ----
    top_vols = df_tum['volume_id'].value_counts().nlargest(6).index.tolist()
    n = len(top_vols)
    cols = min(3,n); rows = math.ceil(n/cols)
    fig, axes = plt.subplots(rows, cols, figsize=(cols*4, rows*4), squeeze=False)
    for i, vol in enumerate(top_vols):
        r=i//cols; c=i%cols; ax=axes[r][c]
        mask = df_tum['volume_id']==vol
        if mask.sum()==0:
            ax.set_visible(False); continue
        if has_cluster:
            ax.scatter(Z[mask,0], Z[mask,1], c=np.array(clusters)[mask.values], cmap='tab10', s=10)
        else:
            ax.scatter(Z[mask,0], Z[mask,1], s=10, color='gray')
        # outlines for types
        edgecols = [type_edge_color(n,e) for n,e in zip(df_tum.loc[mask,'necrosis_present'], df_tum.loc[mask,'edema_present'])]
        ax.scatter(Z[mask,0], Z[mask,1], facecolors='none', edgecolors=edgecols, s=50)
        ax.set_title(f"{vol} ({mask.sum()} slices)"); ax.set_xticks([]); ax.set_yticks([])
    for j in range(i+1, rows*cols):
        r=j//cols; c=j%cols; axes[r][c].axis('off')
    out_grid = out_dir / "UMAP_per_volume_explicit.png"
    plt.suptitle("Per-volume UMAP (top volumes)"); plt.tight_layout(rect=[0,0,1,0.96])
    plt.savefig(out_grid, dpi=200); plt.close()
    print("Saved:", out_grid)

    # ---- cluster counts bar ----
    if has_cluster:
        df_cnt = df_tum[df_tum['volume_id'].isin(top_vols)].groupby(['volume_id', cluster_col]).size().unstack(fill_value=0)
        ax = df_cnt.plot(kind='bar', stacked=True, figsize=(9,4), colormap='tab20')
        plt.ylabel("Slices"); plt.title("Cluster counts per volume (top volumes)")
        out_bar = out_dir / "cluster_counts_by_volume_explicit.png"
        plt.tight_layout(); plt.savefig(out_bar, dpi=180); plt.close()
        print("Saved:", out_bar)

if __name__ == "__main__":
    main()
