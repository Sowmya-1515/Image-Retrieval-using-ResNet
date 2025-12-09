#!/usr/bin/env python3
"""
cluster_improved_with_labels_expanded.py

Usage example (copy-paste, adjust paths):
/usr/local/bin/python3 cluster_improved_with_labels_expanded.py \
  --memmap "/Users/.../feats_resnet50_subset_fixed.memmap" \
  --paths  "/Users/.../paths_subset.txt" \
  --meta   "/Users/.../clustered_metadata_subset.csv" \
  --outdir "/Users/.../clustering_outputs_labeled" \
  --umap_neighbors 60 \
  --umap_components 32 \
  --hdb_min_cluster_size 20 \
  --hdb_min_samples 5 \
  --tumor_only
"""
from pathlib import Path
import argparse, json, sys
import numpy as np
import pandas as pd
from sklearn.preprocessing import StandardScaler
import umap
import hdbscan
import matplotlib
import matplotlib.pyplot as plt
import warnings

warnings.filterwarnings("ignore", category=FutureWarning)

# ---------------- helpers ----------------
def infer_memmap_shape(memmap_path: Path, n_paths=None, feat_dim_guess=2048):
    bytesize = memmap_path.stat().st_size
    for g in (feat_dim_guess, 2048, 1024, 512, 256, 128):
        if bytesize % (4 * g) == 0:
            rows = bytesize // (4 * g)
            return int(rows), int(g)
    if n_paths is not None:
        return int(n_paths), int(feat_dim_guess)
    raise RuntimeError("Cannot infer memmap shape from bytesize=%d" % bytesize)

def load_paths_file(p: Path):
    s = p.read_text(encoding='utf-8').splitlines()
    return [l.strip() for l in s if l.strip()]

def make_columns_unique(df: pd.DataFrame):
    cols = list(df.columns)
    seen = {}
    new_cols = []
    for c in cols:
        if c not in seen:
            seen[c] = 1
            new_cols.append(c)
        else:
            seen[c] += 1
            new_cols.append(f"{c}__dup{seen[c]}")
    df.columns = new_cols
    return df

def compute_cluster_purity_groupby(df_frame, attr):
    rows = []
    if 'cluster' not in df_frame.columns:
        return pd.DataFrame(columns=["cluster","count","purity"])
    df_frame['cluster'] = pd.to_numeric(df_frame['cluster'], errors='coerce').fillna(-1).astype(int)
    grouped = df_frame.groupby('cluster', sort=True)
    for cl, sub in grouped:
        total = len(sub)
        if total == 0:
            continue
        if attr in sub.columns:
            counts = sub[attr].value_counts(dropna=True)
            top_count = counts.iloc[0] if len(counts)>0 else 0
            purity = top_count / total
        else:
            purity = None
        rows.append({"cluster": int(cl), "count": int(total), "purity": float(purity) if purity is not None else None})
    return pd.DataFrame(rows)

# ---------------- CLI ----------------
parser = argparse.ArgumentParser(description="UMAP + HDBSCAN clustering with labels and white-background plotting")
parser.add_argument("--memmap", required=True, help="path to memmap (.memmap) of float32 embeddings")
parser.add_argument("--paths", required=True, help="path to newline-separated image paths (aligned to memmap rows)")
parser.add_argument("--meta", required=False, help="path to metadata CSV (with tumor meta). optional")
parser.add_argument("--outdir", required=False, default=None, help="output folder")
parser.add_argument("--use_first_n", type=int, default=None, help="limit to first N rows for faster runs")
parser.add_argument("--umap_neighbors", type=int, default=60)
parser.add_argument("--umap_min_dist", type=float, default=0.0)
parser.add_argument("--umap_components", type=int, default=32)
parser.add_argument("--umap_random_state", type=int, default=42)
parser.add_argument("--hdb_min_cluster_size", type=int, default=20)
parser.add_argument("--hdb_min_samples", type=int, default=5)
parser.add_argument("--tumor_only", action="store_true", help="if set, filter metadata to tumor_present==1 before clustering")
parser.add_argument("--k_demo", type=int, default=8, help="show top-K demo retrievals saved in summary")
parser.add_argument("--quiet", action="store_true")
args = parser.parse_args()

MEMMAP_PATH = Path(args.memmap)
PATHS_PATH = Path(args.paths)
META_PATH = Path(args.meta) if args.meta else None
OUT_DIR = Path(args.outdir) if args.outdir else (MEMMAP_PATH.parent / "clustering_outputs_labeled")
OUT_DIR.mkdir(parents=True, exist_ok=True)

if not MEMMAP_PATH.exists():
    print("Memmap not found:", MEMMAP_PATH); sys.exit(1)
if not PATHS_PATH.exists():
    print("Paths file not found:", PATHS_PATH); sys.exit(1)

# ---------------- load paths + infer memmap ----------------
paths = load_paths_file(PATHS_PATH)
N_paths = len(paths)
rows, feat_dim = infer_memmap_shape(MEMMAP_PATH, N_paths)
if rows < N_paths:
    print("Warning: memmap rows < number of path entries. Truncating paths.")
    paths = paths[:rows]
elif rows > N_paths:
    print("Warning: memmap rows > number of path entries. Truncating memmap rows to path count.")
    rows = N_paths

if args.use_first_n:
    rows = min(rows, args.use_first_n)
    paths = paths[:rows]

print(f"Loaded {len(paths)} paths. Inferred memmap rows={rows}, feat_dim={feat_dim}")

# load memmap into RAM (careful with memory)
feats_mm = np.memmap(str(MEMMAP_PATH), dtype='float32', mode='r', shape=(rows, feat_dim))
feats = np.asarray(feats_mm[:rows, :], dtype='float32', order='C')
print("Loaded embeddings shape:", feats.shape)

# ---------------- metadata alignment ----------------
df_meta = None
df_aligned = None
if META_PATH and META_PATH.exists():
    df_meta = pd.read_csv(META_PATH)
    df_meta = make_columns_unique(df_meta)
    # attempt to find filename column and make basename mapping
    def get_basename_col(df):
        for c in ['filename','file','image_path','image_filename','fname']:
            if c in df.columns:
                return c
        # fallback: choose first column that contains 'slice' or looks like a path
        for c in df.columns:
            if df[c].astype(str).str.contains(r'slice_|/').any():
                return c
        return df.columns[0]
    bcol = get_basename_col(df_meta)
    # convert to basename only
    df_meta['basename'] = df_meta[bcol].astype(str).apply(lambda s: Path(s).name)
    meta_map = {}
    for _, r in df_meta.iterrows():
        bn = r['basename']
        if bn not in meta_map:
            meta_map[bn] = r.to_dict()
    # align
    aligned = []
    for p in paths:
        bn = Path(p).name
        aligned.append(meta_map.get(bn, None))
    df_aligned = pd.DataFrame([dict(x) if x is not None else {"image_path": paths[i], "basename": Path(paths[i]).name} for i,x in enumerate(aligned)])
    df_aligned = make_columns_unique(df_aligned)
    print(f"Loaded metadata rows: {len(df_meta)}, aligned rows: {len(df_aligned)}")
else:
    print("No metadata CSV provided or file not found. Proceeding without metadata.")

# ---------------- filter to tumor if requested ----------------
use_mask = np.ones(len(paths), dtype=bool)
if args.tumor_only and df_aligned is not None:
    # ensure tumor_present exists
    if 'tumor_present' in df_aligned.columns:
        df_aligned['tumor_present'] = pd.to_numeric(df_aligned['tumor_present'], errors='coerce').fillna(0).astype(int)
        mask = df_aligned['tumor_present'] == 1
        if mask.sum() == 0:
            print("Warning: tumor_only requested but no tumor_present==1 found. Proceeding on all.")
        else:
            use_mask = mask.values
            # filter arrays, paths
            feats = feats[use_mask, :]
            paths = [p for i,p in enumerate(paths) if use_mask[i]]
            df_aligned = df_aligned[use_mask].reset_index(drop=True)
            print(f"Filtering to tumor_present==1 -> {len(paths)} rows")
    else:
        print("tumor_only requested but metadata lacks 'tumor_present'. Proceeding on all.")

# ---------------- standardize and dimension reduction for clustering ----------------
print("Standardizing features (zero mean, unit variance)...")
scaler = StandardScaler()
feats_std = scaler.fit_transform(feats)

print(f"Running UMAP (n_components={args.umap_components}, n_neighbors={args.umap_neighbors})...")
umap_cluster = umap.UMAP(
    n_components=args.umap_components,
    n_neighbors=args.umap_neighbors,
    min_dist=args.umap_min_dist,
    metric='euclidean',
    random_state=args.umap_random_state
)
feats_umap = umap_cluster.fit_transform(feats_std)
print("UMAP clustering shape:", feats_umap.shape)

# ---------------- HDBSCAN ----------------
print(f"Running HDBSCAN (min_cluster_size={args.hdb_min_cluster_size}, min_samples={args.hdb_min_samples})...")
clusterer = hdbscan.HDBSCAN(min_cluster_size=args.hdb_min_cluster_size, min_samples=args.hdb_min_samples, metric='euclidean', cluster_selection_method='eom')
cluster_labels = clusterer.fit_predict(feats_umap)
cluster_labels = np.asarray(cluster_labels).astype(int)
n_clusters = len(set(cluster_labels)) - (1 if -1 in cluster_labels else 0)
n_noise = int((cluster_labels == -1).sum())
print("HDBSCAN result -> clusters:", n_clusters, " noise:", n_noise, "/", len(cluster_labels))

# ---------------- 2D UMAP for visualization ----------------
print("Running 2D UMAP for visualization...")
umap_vis = umap.UMAP(n_components=2, n_neighbors=max(15, min(100, args.umap_neighbors)), min_dist=0.0, random_state=args.umap_random_state)
vis2d = umap_vis.fit_transform(feats_std)

# ---------------- assemble outputs & save metadata ----------------
out_meta = pd.DataFrame({
    "image_path": paths,
    "cluster": cluster_labels,
    "umap0": vis2d[:,0],
    "umap1": vis2d[:,1]
})
# attach aligned metadata if present (don't override cluster/umap columns)
if df_aligned is not None:
    df_aligned_clean = df_aligned.copy()
    for c in ('cluster','umap0','umap1'):
        if c in df_aligned_clean.columns:
            df_aligned_clean = df_aligned_clean.drop(columns=[c])
    df_aligned_clean = make_columns_unique(df_aligned_clean)
    out_meta = pd.concat([out_meta.reset_index(drop=True), df_aligned_clean.reset_index(drop=True)], axis=1)

OUT_META_CSV = OUT_DIR / "clustered_metadata_expanded.csv"
out_meta.to_csv(OUT_META_CSV, index=False)
print("Saved clustered metadata to:", OUT_META_CSV)

# ---------------- compute purity (tumor_size_bin if available) ----------------
if 'tumor_size_bin' in out_meta.columns:
    purity_df = compute_cluster_purity_groupby(out_meta, 'tumor_size_bin')
    purity_csv = OUT_DIR / "cluster_purity_tumor_size_bin_expanded.csv"
    purity_df.to_csv(purity_csv, index=False)
    print("Saved per-cluster purity to:", purity_csv)
else:
    print("No 'tumor_size_bin' in metadata; skipping purity computation for that attribute.")

# ---------------- plotting: white background main + zoomed clusters ----------------
print("Preparing enhanced plots (white background) ...")
plt.rcParams["figure.facecolor"] = "white"
plt.rcParams["axes.facecolor"] = "white"
plt.rcParams["savefig.facecolor"] = "white"
matplotlib_colormap = matplotlib.colormaps.get_cmap("tab20")

unique_labels = sorted(list(np.unique(out_meta['cluster'].values)))
counts = out_meta['cluster'].value_counts().to_dict()

fig, ax = plt.subplots(figsize=(14,10), dpi=200)
ax.set_facecolor('white')

# scatter noise first
noise_mask = out_meta['cluster'] == -1
if noise_mask.any():
    ax.scatter(out_meta.loc[noise_mask,'umap0'], out_meta.loc[noise_mask,'umap1'],
               c='lightgray', s=6, alpha=0.35, label='noise')

# non-noise clusters
non_noise = out_meta[out_meta['cluster'] != -1]
for i, lab in enumerate(sorted(non_noise['cluster'].unique())):
    sel = non_noise['cluster'] == lab
    color = matplotlib_colormap(i / max(1, len(unique_labels)-1))
    ax.scatter(non_noise.loc[sel,'umap0'], non_noise.loc[sel,'umap1'],
               c=[color], s=22, alpha=0.85, label=str(lab))

# centroids and labels (with tumor attributes if present)
centroids = out_meta.groupby('cluster')[['umap0','umap1']].median()
for cl, r in centroids.iterrows():
    ax.scatter(r['umap0'], r['umap1'], c='black', s=120, marker='X', zorder=11)
    cnt = int(counts.get(cl, 0))
    label_text = f"{cl} (n={cnt})"
    extras = []
    if 'tumor_size_bin' in out_meta.columns:
        mv = out_meta[out_meta['cluster']==cl]['tumor_size_bin'].mode(dropna=True)
        if len(mv)>0: extras.append(str(mv.iloc[0]))
    if 'laterality' in out_meta.columns:
        mv = out_meta[out_meta['cluster']==cl]['laterality'].mode(dropna=True)
        if len(mv)>0: extras.append(str(mv.iloc[0]))
    if 'necrosis_present' in out_meta.columns:
        mv = out_meta[out_meta['cluster']==cl]['necrosis_present'].mode(dropna=True)
        if len(mv)>0: extras.append("necrosis:Y" if int(mv.iloc[0])==1 else "necrosis:N")
    if 'edema_present' in out_meta.columns:
        mv = out_meta[out_meta['cluster']==cl]['edema_present'].mode(dropna=True)
        if len(mv)>0: extras.append("edema:Y" if int(mv.iloc[0])==1 else "edema:N")
    if extras:
        label_text += " | " + " | ".join(extras)
    ax.text(r['umap0'] + 0.15, r['umap1'] + 0.15, label_text, fontsize=8, color='black',
            bbox=dict(facecolor='white', edgecolor='black', alpha=0.85, pad=2))

ax.set_title("UMAP + HDBSCAN clusters (labeled, white background)", fontsize=16, color='black')
ax.set_xlabel("UMAP-0", color='black'); ax.set_ylabel("UMAP-1", color='black')
ax.tick_params(colors='black')

# legend
handles, labels = ax.get_legend_handles_labels()
if handles:
    ax.legend(handles, labels, title="Clusters / noise", bbox_to_anchor=(1.02,1), loc='upper left', fontsize='small')

plt.tight_layout()
PLOT_MAIN = OUT_DIR / "umap_hdbscan_clusters_labeled.png"
plt.savefig(PLOT_MAIN, dpi=300, facecolor='white', bbox_inches='tight')
plt.close()
print("Saved labeled cluster plot to:", PLOT_MAIN)

# ---------- ZOOMED-IN CLUSTER PLOTS ----------
zoom_dir = OUT_DIR / "cluster_zoom"
zoom_dir.mkdir(exist_ok=True, parents=True)
PAD = 1.2
for cl in unique_labels:
    sel_mask = out_meta['cluster'] == cl
    if sel_mask.sum() == 0:
        continue
    xs = out_meta.loc[sel_mask,'umap0'].values
    ys = out_meta.loc[sel_mask,'umap1'].values
    x_min, x_max = xs.min(), xs.max()
    y_min, y_max = ys.min(), ys.max()
    x_center = (x_min + x_max)/2
    y_center = (y_min + y_max)/2
    span = max((x_max - x_min), (y_max - y_min), 0.5)
    half = PAD * span
    xmin, xmax = x_center - half, x_center + half
    ymin, ymax = y_center - half, y_center + half

    fig, ax = plt.subplots(figsize=(6,6), dpi=200)
    ax.set_facecolor('white')
    # faint background of all points
    ax.scatter(out_meta['umap0'], out_meta['umap1'], c='lightgray', s=6, alpha=0.25)
    # foreground cluster
    i = unique_labels.index(cl)
    color = matplotlib_colormap(i / max(1, len(unique_labels)-1))
    ax.scatter(xs, ys, c=[color], s=25, alpha=0.95)
    cent = centroids.loc[cl]
    ax.scatter(cent['umap0'], cent['umap1'], c='black', s=80, marker='X')
    ax.set_xlim(xmin, xmax); ax.set_ylim(ymin, ymax)
    ax.set_title(f"Cluster {cl} (n={sel_mask.sum()}) — zoom", color='black')
    ax.set_xlabel("UMAP-0", color='black'); ax.set_ylabel("UMAP-1", color='black')
    ax.text(cent['umap0']+0.06, cent['umap1']+0.06, f"{cl} (n={sel_mask.sum()})", fontsize=9,
            bbox=dict(facecolor='white', edgecolor='black', alpha=0.85, pad=2))
    plt.tight_layout()
    fn = zoom_dir / f"cluster_{int(cl):03d}_zoom.png"
    plt.savefig(fn, dpi=250, facecolor='white', bbox_inches='tight')
    plt.close()

print("Saved cluster zoom images to:", zoom_dir)

# ---------------- summary JSON ----------------
summary = {
    "out_meta_csv": str(OUT_META_CSV),
    "plot_main": str(PLOT_MAIN),
    "zoom_dir": str(zoom_dir),
    "n_clusters": int(n_clusters),
    "n_noise": int(n_noise),
    "rows": int(len(out_meta))
}
json.dump(summary, open(OUT_DIR / "clustering_expanded_summary.json", "w"), indent=2)
print("\nSummary saved to:", OUT_DIR / "clustering_expanded_summary.json")
print("Done.")
