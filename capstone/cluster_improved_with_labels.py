#!/usr/bin/env python3
"""
cluster_improved_with_labels.py
Run clustering (UMAP + HDBSCAN) on a memmap of embeddings and save:
 - clustered metadata CSV
 - per-cluster purity summary CSV
 - 2D UMAP PNG with cluster centroids annotated by majority tumor attributes
Usage (example):
  /usr/local/bin/python3 cluster_improved_with_labels.py \
    --memmap "/path/to/feats_resnet50_subset_fixed.memmap" \
    --paths  "/path/to/paths_subset.txt" \
    --meta   "/path/to/index_with_tumor_meta.csv" \
    --outdir "/path/to/outdir" \
    --tumor_only
"""

from pathlib import Path
import argparse, json
import numpy as np
import pandas as pd
from sklearn.preprocessing import StandardScaler
import umap
import hdbscan
import matplotlib.pyplot as plt
import matplotlib
matplotlib.use("Agg")

# ----------------- helpers -----------------
def infer_memmap_shape(memmap_path, n_paths=None, feat_dim_guess=2048):
    bytesize = memmap_path.stat().st_size
    for g in (feat_dim_guess, 2048, 1024, 512, 256, 128):
        if bytesize % (4 * g) == 0:
            rows = bytesize // (4 * g)
            return int(rows), int(g)
    if n_paths is not None:
        return int(n_paths), int(feat_dim_guess)
    raise RuntimeError("Cannot infer memmap shape. bytesize=%d" % bytesize)

def make_columns_unique(df):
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

def majority_label_for_cluster(df_sub, attrs, max_chars=36):
    parts = []
    for a in attrs:
        if a in df_sub.columns:
            try:
                top = df_sub[a].value_counts(dropna=True).idxmax()
            except Exception:
                top = None
            if pd.isna(top) or top is None:
                continue
            # convert numeric flags to Yes/No for readability
            if str(a).lower() in ("necrosis_present","edema_present"):
                parts.append(f"{a.split('_')[0]}:{'Y' if int(top) else 'N'}")
            else:
                parts.append(f"{str(top)}")
    label = " | ".join(parts)
    if len(label) > max_chars:
        label = label[:max_chars-3] + "..."
    if label == "":
        label = "unknown"
    return label

# ----------------- argument parsing -----------------
p = argparse.ArgumentParser()
p.add_argument('--memmap', required=True, help="path to features memmap (.memmap)")
p.add_argument('--paths', required=True, help="path to newline paths file")
p.add_argument('--meta', required=False, help="metadata CSV (index_with_tumor_meta.csv or clustered metadata)")
p.add_argument('--outdir', required=False, default="cluster_out", help="output folder")
p.add_argument('--use_first_n', type=int, default=None, help="limit to first N rows (useful for testing)")
p.add_argument('--umap_neighbors', type=int, default=60)
p.add_argument('--umap_components', type=int, default=32)
p.add_argument('--umap_min_dist', type=float, default=0.0)
p.add_argument('--hdb_min_cluster_size', type=int, default=20)
p.add_argument('--hdb_min_samples', type=int, default=5)
p.add_argument('--tumor_only', action='store_true', help="restrict clustering to tumor_present==1 if metadata available")
p.add_argument('--k_demo', type=int, default=5, help="how many example retrievals to print in demo mode (not used here)")
args = p.parse_args()

MEMMAP = Path(args.memmap)
PATHS = Path(args.paths)
META = Path(args.meta) if args.meta else None
OUTDIR = Path(args.outdir)
OUTDIR.mkdir(parents=True, exist_ok=True)

# ----------------- load paths + memmap -----------------
if not MEMMAP.exists():
    raise SystemExit(f"Memmap not found: {MEMMAP}")
if not PATHS.exists():
    raise SystemExit(f"Paths file not found: {PATHS}")
paths = [l.strip() for l in PATHS.read_text(encoding='utf-8').splitlines() if l.strip()]
N_paths = len(paths)
rows, feat_dim = infer_memmap_shape(MEMMAP, N_paths)
if rows > N_paths:
    rows = N_paths
print("Paths loaded:", N_paths, "| memmap rows:", rows, "feat_dim:", feat_dim)
feats_mm = np.memmap(str(MEMMAP), dtype='float32', mode='r', shape=(rows, feat_dim))
feats = np.asarray(feats_mm[:rows, :], dtype='float32', order='C')
if args.use_first_n:
    rows = min(rows, args.use_first_n)
    feats = feats[:rows]
    paths = paths[:rows]

# ----------------- load metadata and align -----------------
df_meta = None
if META and META.exists():
    df_meta = pd.read_csv(META)
    df_meta = make_columns_unique(df_meta)
    # align by filename basename
    def basename_of_row(r):
        for c in ('image_path','filename','fname','file'):
            if c in r and pd.notna(r[c]):
                return Path(str(r[c])).name
        return None
    df_meta['fname'] = df_meta.apply(lambda r: basename_of_row(r), axis=1)
    # build map of first occurrence
    meta_map = {}
    for _, row in df_meta.iterrows():
        fname = row.get('fname')
        if pd.isna(fname):
            continue
        fname = str(fname)
        if fname not in meta_map:
            meta_map[fname] = row.to_dict()
    aligned = []
    for pth in paths:
        b = Path(pth).name
        aligned.append(meta_map.get(b, {}))
    df_aligned = pd.DataFrame(aligned)
    # ensure tumor_present numeric if exists
    if 'tumor_present' in df_aligned.columns:
        df_aligned['tumor_present'] = pd.to_numeric(df_aligned['tumor_present'], errors='coerce').fillna(0).astype(int)
    else:
        df_aligned['tumor_present'] = 0
    print("Metadata aligned. Rows:", len(df_aligned))
else:
    df_aligned = pd.DataFrame([{} for _ in paths])
    df_aligned['tumor_present'] = 0
    print("No metadata provided or file missing; proceeding without tumor flags.")

# ----------------- optionally filter tumor slices -----------------
use_mask = np.ones(len(paths), dtype=bool)
if args.tumor_only:
    if 'tumor_present' in df_aligned.columns:
        use_mask = df_aligned['tumor_present'].fillna(0).astype(int).values == 1
        print("Applying tumor_only filter: kept", int(use_mask.sum()), "of", len(use_mask))
    else:
        print("tumor_only requested but metadata has no tumor_present. Ignoring tumor_only.")
if use_mask.sum() < len(use_mask):
    feats = feats[use_mask, :]
    paths = [p for i,p in enumerate(paths) if use_mask[i]]
    df_aligned = df_aligned[use_mask].reset_index(drop=True)

# ----------------- standardize and UMAP -----------------
scaler = StandardScaler()
feats_std = scaler.fit_transform(feats)

print("Running UMAP (components=%d, neighbors=%d)..." % (args.umap_components, args.umap_neighbors))
umap_cluster = umap.UMAP(n_components=args.umap_components, n_neighbors=args.umap_neighbors,
                         min_dist=args.umap_min_dist, metric='euclidean', random_state=42)
feats_umap = umap_cluster.fit_transform(feats_std)

# ----------------- HDBSCAN -----------------
print("Running HDBSCAN (min_cluster_size=%d min_samples=%s)..." % (args.hdb_min_cluster_size, str(args.hdb_min_samples)))
clusterer = hdbscan.HDBSCAN(min_cluster_size=args.hdb_min_cluster_size,
                            min_samples=args.hdb_min_samples,
                            metric='euclidean',
                            cluster_selection_method='eom')
labels = clusterer.fit_predict(feats_umap)
labels = np.asarray(labels, dtype=int)
n_clusters = len(set(labels)) - (1 if -1 in labels else 0)
n_noise = int((labels == -1).sum())
print("Clusters:", n_clusters, "Noise:", n_noise)

# ----------------- 2D UMAP for visualization -----------------
umap_2d = umap.UMAP(n_components=2, n_neighbors=50, min_dist=0.0, random_state=42)
vis2d = umap_2d.fit_transform(feats_std)

# ----------------- assemble out_meta -----------------
out_meta = pd.DataFrame({
    "image_path": paths,
    "cluster": labels,
    "umap0": vis2d[:,0],
    "umap1": vis2d[:,1]
})
# append aligned metadata columns (avoid collisions)
if df_aligned is not None and not df_aligned.empty:
    df_copy = df_aligned.copy()
    for c in ('cluster','umap0','umap1'):
        if c in df_copy.columns:
            df_copy = df_copy.drop(columns=[c])
    out_meta = pd.concat([out_meta.reset_index(drop=True), df_copy.reset_index(drop=True)], axis=1)

out_csv = OUTDIR / "clustered_metadata_labeled.csv"
out_meta.to_csv(out_csv, index=False)
print("Saved clustered metadata:", out_csv)

# ----------------- compute per-cluster majority labels -----------------
attrs_of_interest = ['tumor_size_bin','laterality','necrosis_present','edema_present']
cluster_info = []
unique_clusters = sorted(np.unique(labels))
for cl in unique_clusters:
    sub = out_meta[out_meta['cluster'] == cl]
    count = len(sub)
    label_text = majority_label_for_cluster(sub, attrs_of_interest)
    cluster_info.append({'cluster': int(cl), 'count': int(count), 'label': label_text})
cluster_info_df = pd.DataFrame(cluster_info).sort_values('cluster')
purity_csv = OUTDIR / "cluster_label_summary.csv"
cluster_info_df.to_csv(purity_csv, index=False)
print("Saved per-cluster label summary:", purity_csv)

# ----------------- annotate and save 2D plot -----------------
print("Plotting labeled 2D UMAP...")
plt.style.use('dark_background')
fig, ax = plt.subplots(figsize=(12,10))
# color map (distinct colors for clusters excluding -1)
all_clusters = [c for c in unique_clusters if c != -1]
palette = plt.get_cmap("tab20", max(2, len(all_clusters)))
# scatter
for c in unique_clusters:
    sel = out_meta['cluster'] == c
    xs = out_meta.loc[sel, 'umap0'].values
    ys = out_meta.loc[sel, 'umap1'].values
    if c == -1:
        ax.scatter(xs, ys, s=12, c='gray', alpha=0.25, label='noise')
    else:
        color = palette(all_clusters.index(c) % 20)
        ax.scatter(xs, ys, s=18, c=[color], alpha=0.8, label=f"cluster {c}")
# compute centroids and put labels
for entry in cluster_info:
    cl = entry['cluster']
    if cl == -1:
        continue
    sub = out_meta[out_meta['cluster'] == cl]
    if len(sub) == 0:
        continue
    cx = sub['umap0'].median()
    cy = sub['umap1'].median()
    text = entry['label']
    # draw a white circle marker for centroid
    ax.scatter([cx], [cy], s=120, c='white', marker='o', edgecolors='black', linewidths=0.5, zorder=10)
    # annotate
    ax.annotate(text, xy=(cx,cy), xytext=(5,5), textcoords='offset points',
                fontsize=9, color='white', bbox=dict(facecolor='black', alpha=0.6, boxstyle='round,pad=0.3'))
ax.set_xlabel("UMAP-0"); ax.set_ylabel("UMAP-1")
ax.set_title("UMAP + HDBSCAN clusters (labeled by majority tumor attributes)")
ax.legend(loc='upper left', bbox_to_anchor=(1.02,1), title="Clusters", fontsize='small')
plt.tight_layout()
plot_path = OUTDIR / "umap_hdbscan_clusters_labeled.png"
plt.savefig(plot_path, dpi=220)
plt.close()
print("Saved labeled cluster plot:", plot_path)

# ----------------- save parameters -----------------
params = {
    "umap_neighbors": args.umap_neighbors,
    "umap_components": args.umap_components,
    "hdb_min_cluster_size": args.hdb_min_cluster_size,
    "hdb_min_samples": args.hdb_min_samples,
    "num_rows": int(len(out_meta))
}
json.dump(params, open(OUTDIR / "clustering_params.json","w"))
print("Done.")

