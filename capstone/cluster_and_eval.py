#!/usr/bin/env python3
"""
cluster_and_eval.py

Usage:
    python3 cluster_and_eval.py

What it does:
 - Loads features memmap + paths file + metadata CSV
 - Runs UMAP (low-dim for HDBSCAN, and 2D for plotting)
 - Runs HDBSCAN clustering
 - Plots 2D UMAP colored by cluster (and noise)
 - Computes cluster purity for a chosen attribute (e.g., 'tumor_size_bin')
 - Saves merged CSV with cluster labels
 - Exposes a small retrieval function that prioritizes same-cluster neighbors
"""

import os
from pathlib import Path
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from tqdm import tqdm

# clustering / manifold
import umap
try:
    import hdbscan
except Exception as e:
    raise ImportError(
        "hdbscan not available. Install with:\n"
        "pip install hdbscan\n\n"
        "On macOS you may need Xcode command line tools or use conda."
    )

from sklearn.preprocessing import StandardScaler
from sklearn.metrics import pairwise_distances
from collections import Counter, defaultdict

# -------------------- USER CONFIG (edit paths and params) --------------------
MMAP = "/Users/sowmyaalamuri/Desktop/Capstoneproject /brats_slices_224/pipeline_output_fast/feats_resnet50_subset.memmap"
PATHS_FILE = "/Users/sowmyaalamuri/Desktop/Capstoneproject /brats_slices_224/pipeline_output_fast/paths_subset.txt"
META_CSV = "/Users/sowmyaalamuri/Desktop/Capstoneproject /brats_slices_224/index_with_tumor_meta.csv"

OUT_DIR = "/Users/sowmyaalamuri/Desktop/Capstoneproject /brats_slices_224/pipeline_output_fast/clustering_outputs"
os.makedirs(OUT_DIR, exist_ok=True)

FEAT_DIM = 2048       # ResNet50 features
MAX_EVAL_QUERIES = 500   # how many queries to evaluate retrieval on (subset for speed)

# UMAP / HDBSCAN params
UMAP_CLUST_DIMS = 10       # reduce to 10 dims for clustering
UMAP_PLOT_DIMS = 2         # reduce to 2 dims for plotting
UMAP_N_NEIGHBORS = 30
UMAP_MIN_DIST = 0.0
UMAP_RANDOM_STATE = 42

HDBSCAN_MIN_CLUSTER_SIZE = 20
HDBSCAN_MIN_SAMPLES = None  # None -> default to min_cluster_size * some heuristic
HDBSCAN_METRIC = 'euclidean'

# attribute to compute purity for (choose a column from your metadata)
PURITY_ATTR = 'tumor_size_bin'   # example: 'tumor_size_bin' or 'laterality' or 'tumor_present'
# -----------------------------------------------------------------------------


def load_features_and_paths(mmap_path, paths_file, feat_dim):
    # read paths
    with open(paths_file, 'r') as fh:
        paths = [p.strip() for p in fh.readlines()]
    N = len(paths)
    # open memmap (read-only)
    feats = np.memmap(mmap_path, dtype='float32', mode='r', shape=(N, feat_dim))
    # convert to numpy array if small; otherwise keep memmap view
    print(f"Loaded memmap: {mmap_path} → shape {feats.shape}")
    return feats, paths


def load_metadata(meta_csv):
    df = pd.read_csv(meta_csv)
    print(f"Loaded metadata CSV: {meta_csv} → rows: {len(df)} columns: {list(df.columns)}")
    return df


def build_path_to_meta_map(meta_df):
    # map filename -> metadata row (as Series)
    mapping = {}
    for _, row in meta_df.iterrows():
        # choose column that contains the image filename or path
        if 'image_path' in meta_df.columns:
            key = Path(str(row['image_path'])).name
        elif 'local_path' in meta_df.columns:
            key = Path(str(row['local_path'])).name
        else:
            # fallback: try 'filename' or use index
            key = str(row.get('filename', '')) or str(row.name)
        mapping[key] = row
    return mapping


def run_umap_for_clustering(feats, n_components=10, n_neighbors=30, min_dist=0.0, random_state=42):
    print("Standardizing features (zero mean, unit var) before UMAP...")
    s = StandardScaler(with_mean=True, with_std=True)
    feats_scaled = s.fit_transform(feats)  # memmap -> ndarray when scaled
    print("Running UMAP (clustering dims)...")
    reducer = umap.UMAP(
        n_components=n_components,
        n_neighbors=n_neighbors,
        min_dist=min_dist,
        random_state=random_state,
        metric='euclidean',
    )
    emb = reducer.fit_transform(feats_scaled)
    return emb, reducer, s


def run_umap_for_plot(feats, n_components=2, reducer_for_plot=None, random_state=42):
    # you can run another UMAP for plot or reuse reducer with different n_components (not recommended)
    print("Running UMAP for 2D plotting (this preserves neighborhood structure)")
    reducer2 = umap.UMAP(
        n_components=n_components,
        n_neighbors=UMAP_N_NEIGHBORS,
        min_dist=UMAP_MIN_DIST,
        random_state=random_state,
        metric='euclidean'
    )
    emb2 = reducer2.fit_transform(feats)
    return emb2, reducer2


def run_hdbscan(embeddings, min_cluster_size=20, min_samples=None, metric='euclidean'):
    print("Running HDBSCAN...")
    clusterer = hdbscan.HDBSCAN(min_cluster_size=min_cluster_size,
                                min_samples=min_samples,
                                metric=metric,
                                prediction_data=True)
    labels = clusterer.fit_predict(embeddings)
    # labels = -1 for noise; >=0 for cluster ids
    n_clusters = len(set(labels)) - (1 if -1 in labels else 0)
    print(f"HDBSCAN found {n_clusters} clusters (noise count = {(labels == -1).sum()})")
    return labels, clusterer


def compute_cluster_purity(labels, paths, meta_map, attribute):
    """
    Purity: for each cluster (excluding noise), fraction of members that share the majority attribute value.
    Returns overall weighted purity and per-cluster table.
    """
    cluster_to_members = defaultdict(list)
    for idx, lbl in enumerate(labels):
        cluster_to_members[lbl].append(idx)

    cluster_rows = []
    total_correct = 0
    total_count = 0
    for cl, members in cluster_to_members.items():
        if cl == -1:  # noise cluster
            continue
        attr_counts = Counter()
        for idx in members:
            fname = Path(paths[idx]).name
            meta = meta_map.get(fname, None)
            if meta is None:
                val = None
            else:
                val = meta.get(attribute, None)
            attr_counts[str(val)] += 1
        if len(members) == 0:
            continue
        majority_val, majority_count = attr_counts.most_common(1)[0]
        purity = majority_count / len(members)
        cluster_rows.append({
            "cluster": cl,
            "members": len(members),
            "majority_value": majority_val,
            "majority_count": majority_count,
            "purity": purity
        })
        total_correct += majority_count
        total_count += len(members)

    overall_weighted_purity = total_correct / total_count if total_count > 0 else float('nan')
    cluster_df = pd.DataFrame(cluster_rows).sort_values("members", ascending=False)
    return overall_weighted_purity, cluster_df


def save_clustered_metadata(meta_df, paths, labels, out_csv):
    # build mapping and append cluster label column
    # meta_df may contain full dataset; we'll produce a CSV only for clustered paths (subset)
    rows = []
    path_to_meta = build_path_to_meta_map(meta_df)
    for i, p in enumerate(paths):
        fname = Path(p).name
        meta_row = path_to_meta.get(fname)
        row = meta_row.to_dict() if meta_row is not None else {}
        row.update({"image_filename": fname, "image_path": p, "cluster": int(labels[i])})
        rows.append(row)
    out_df = pd.DataFrame(rows)
    out_df.to_csv(out_csv, index=False)
    print(f"Saved clustered metadata to: {out_csv}")
    return out_df


def plot_2d_clusters(emb2d, labels, paths, meta_map, out_png, title="UMAP + HDBSCAN clusters"):
    import matplotlib.pyplot as plt
    plt.figure(figsize=(10, 8))
    # color map - noise in grey
    unique_labels = np.unique(labels)
    # prepare colors ignoring -1
    palette = plt.cm.get_cmap("tab20", len(unique_labels))
    for lbl in np.unique(labels):
        mask = labels == lbl
        if lbl == -1:
            color = (0.6, 0.6, 0.6, 0.5)
            label_name = "noise"
            zorder = 1
            s = 6
        else:
            color = palette(int(lbl % 20))
            label_name = f"cluster {lbl}"
            zorder = 2
            s = 10
        plt.scatter(emb2d[mask, 0], emb2d[mask, 1], c=[color], label=label_name, s=s, alpha=0.8, zorder=zorder)

    plt.legend(loc='best', markerscale=2, fontsize=8)
    plt.title(title)
    plt.xlabel("UMAP1")
    plt.ylabel("UMAP2")
    plt.tight_layout()
    plt.savefig(out_png, dpi=150)
    print(f"Saved cluster plot to: {out_png}")
    plt.close()


def retrieval_with_cluster_preference(query_idx, feats, labels, paths, topk=10):
    """
    Retrieve top-k images for query index, preferring same-cluster members.
    Approach:
      1. find cluster of query -> get candidate set = same cluster (excluding query)
      2. rank candidates by cosine similarity and return top-k if available
      3. if not enough candidates, fallback to global nearest neighbors
    """
    from sklearn.metrics.pairwise import cosine_similarity
    qvec = feats[query_idx:query_idx+1]
    sims = (feats @ qvec.T).squeeze()  # assuming feats are L2-normalized or comparable
    q_cluster = labels[query_idx]

    # exclude the query itself
    sims[query_idx] = -np.inf

    same_cluster_idx = np.where(labels == q_cluster)[0].tolist() if q_cluster != -1 else []
    same_cluster_idx = [i for i in same_cluster_idx if i != query_idx]

    # rank same-cluster
    ranked_same = sorted(same_cluster_idx, key=lambda i: -sims[i])
    results = []
    for i in ranked_same:
        results.append((i, float(sims[i])))
        if len(results) >= topk:
            break

    # fallback to global nearest neighbors if needed
    if len(results) < topk:
        global_rank = list(np.argsort(-sims))
        for i in global_rank:
            if i == query_idx:
                continue
            if i in [r[0] for r in results]:
                continue
            results.append((i, float(sims[i])))
            if len(results) >= topk:
                break
    return results


def main():
    # --- load
    feats_memmap, paths = load_features_and_paths(MMAP, PATHS_FILE, FEAT_DIM)
    # optional: convert to dense float32 array (if subset is small) for faster compute
    print("Converting memmap to dense array (this may use RAM).")
    feats = np.array(feats_memmap, dtype='float32', copy=True)
    # normalize features for cosine-similarity stability
    feats = feats / (np.linalg.norm(feats, axis=1, keepdims=True) + 1e-12)

    meta_df = load_metadata(META_CSV)
    meta_map = build_path_to_meta_map(meta_df)

    # --- UMAP for clustering dims
    emb_clust, reducer_clust, scaler = run_umap_for_clustering(
        feats, n_components=UMAP_CLUST_DIMS,
        n_neighbors=UMAP_N_NEIGHBORS,
        min_dist=UMAP_MIN_DIST,
        random_state=UMAP_RANDOM_STATE
    )

    # --- HDBSCAN clustering
    labels, clusterer = run_hdbscan(
        emb_clust, min_cluster_size=HDBSCAN_MIN_CLUSTER_SIZE,
        min_samples=HDBSCAN_MIN_SAMPLES, metric=HDBSCAN_METRIC
    )

    # --- UMAP for 2D plot (use same scaled feats)
    emb2d, reducer2 = run_umap_for_plot(scaler.transform(feats), n_components=2, reducer_for_plot=None)

    # --- save labels + compute purity
    out_csv = os.path.join(OUT_DIR, "clustered_metadata_subset.csv")
    clustered_df = save_clustered_metadata(meta_df, paths, labels, out_csv)

    overall_purity, cluster_df = compute_cluster_purity(labels, paths, meta_map, PURITY_ATTR)
    print(f"\nOverall weighted purity for attribute '{PURITY_ATTR}': {overall_purity:.4f}")
    cluster_df_path = os.path.join(OUT_DIR, "cluster_purity_by_cluster.csv")
    cluster_df.to_csv(cluster_df_path, index=False)
    print(f"Per-cluster purity saved to: {cluster_df_path}")

    # --- plot
    out_png = os.path.join(OUT_DIR, "umap_hdbscan_clusters.png")
    plot_2d_clusters(emb2d, labels, paths, meta_map, out_png)

    # --- quick retrieval examples
    print("\nExample retrievals (cluster-aware) for first 5 queries:")
    for q in range(min(5, len(paths))):
        res = retrieval_with_cluster_preference(q, feats, labels, paths, topk=8)
        print(f"\nQuery idx {q} path: {paths[q]}  cluster: {labels[q]}")
        for rank, (i, sim) in enumerate(res):
            print(f"  rank {rank+1}: idx={i} sim={sim:.4f} cluster={labels[i]} path={paths[i]}")

    print("\nDone. All outputs saved to:", OUT_DIR)


if __name__ == "__main__":
    main()
