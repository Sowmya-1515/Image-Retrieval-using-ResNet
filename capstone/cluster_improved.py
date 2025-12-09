#!/usr/bin/env python3
"""
cluster_and_retrieval_full.py

Full pipeline:
 - load embeddings memmap + image paths
 - align metadata (index_with_tumor_meta / clustered metadata)
 - PCA -> UMAP (clustering space) -> HDBSCAN
 - compute cluster summaries / purity
 - build NearestNeighbors (cosine) index for top-k retrieval
 - functions to query top-k and predict tumor details (cluster-majority + neighbor-majority)
 - save clustered metadata, purity csv, 2D UMAP plot, and retrieval helper files

Dependencies:
  numpy, pandas, scikit-learn, umap-learn, hdbscan, matplotlib, pillow

Run example:
  python3 cluster_and_retrieval_full.py --memmap /path/to/feats.memmap --paths /path/to/paths.txt --meta /path/to/meta.csv --outdir /path/to/out --use_first_n 5000
"""

import argparse, json, time
from pathlib import Path
import numpy as np
import pandas as pd
from sklearn.preprocessing import StandardScaler, normalize
from sklearn.decomposition import PCA
from sklearn.neighbors import NearestNeighbors
import umap
import hdbscan
import matplotlib.pyplot as plt
from datetime import datetime
import warnings
warnings.filterwarnings("ignore")

# ---------------- helpers ----------------
def infer_memmap_shape(memmap_path: Path, n_paths=None, feat_dim_guess=2048):
    b = memmap_path.stat().st_size
    for g in (feat_dim_guess, 2048, 1024, 512, 256, 128):
        if b % (4*g) == 0:
            rows = b // (4*g)
            return int(rows), int(g)
    if n_paths is not None:
        return int(n_paths), int(feat_dim_guess)
    raise RuntimeError("Cannot infer memmap shape; bytesize=%d" % b)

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

def align_metadata_to_paths(df_meta, paths):
    # produce df_aligned with same order as paths
    df_meta = make_columns_unique(df_meta)
    # find filename column if exists
    possible_cols = ['image_path','local_path','filename','fname','image_filename','image']
    found = None
    for c in possible_cols:
        if c in df_meta.columns:
            found = c
            break
    if found is None:
        # fallback: try to build from index or h5_file
        df_meta['fname'] = df_meta.apply(lambda r: str(r.get('h5_file','')).strip(), axis=1)
        found = 'fname'
    if found != 'fname':
        df_meta['fname'] = df_meta[found].astype(str).apply(lambda p: Path(p).name)
    meta_map = {}
    for _, row in df_meta.iterrows():
        fn = row['fname']
        if fn not in meta_map:
            meta_map[fn] = row.to_dict()
    aligned = []
    for p in paths:
        fn = Path(p).name
        aligned.append(meta_map.get(fn, None))
    # create DataFrame: if entry missing, fill minimal info
    rows = []
    for i, val in enumerate(aligned):
        if val is None:
            rows.append({'image_path': paths[i], 'fname': Path(paths[i]).name})
        else:
            d = dict(val)
            # ensure image_path and fname present
            d.setdefault('image_path', paths[i])
            d.setdefault('fname', Path(paths[i]).name)
            rows.append(d)
    return pd.DataFrame(rows)

def compute_cluster_purity(df, attr):
    rows = []
    if attr not in df.columns:
        return pd.DataFrame(columns=['cluster','count','purity'])
    df['cluster'] = pd.to_numeric(df['cluster'], errors='coerce').fillna(-1).astype(int)
    grouped = df.groupby('cluster', sort=True)
    for cl, sub in grouped:
        total = len(sub)
        if total == 0:
            continue
        counts = sub[attr].value_counts(dropna=True)
        top = counts.iloc[0] if len(counts)>0 else 0
        rows.append({'cluster': int(cl), 'count': int(total), 'purity': float(top) / float(total)})
    return pd.DataFrame(rows)

def majority_vote_attr(df_rows, attr):
    """Given a DataFrame slice of metadata rows, return majority value (and frequency)."""
    if attr not in df_rows.columns:
        return None, 0.0
    vc = df_rows[attr].value_counts(dropna=True)
    if vc.empty:
        return None, 0.0
    top = vc.index[0]
    frac = vc.iloc[0] / float(vc.sum())
    return top, frac

# ---------------- pipeline ----------------
def main(args):
    t0 = time.time()
    MEMMAP = Path(args.memmap)
    PATHS = Path(args.paths)
    META = Path(args.meta) if args.meta else None
    OUTDIR = Path(args.outdir) if args.outdir else MEMMAP.parent / "cluster_retrieval_output"
    OUTDIR.mkdir(parents=True, exist_ok=True)

    # load paths
    paths = [l.strip() for l in PATHS.read_text(encoding='utf-8').splitlines() if l.strip()]
    N_paths = len(paths)
    rows, feat_dim = infer_memmap_shape(MEMMAP, n_paths=N_paths)
    if rows < N_paths:
        print("Warning: memmap rows < number of paths. Truncating paths.")
        paths = paths[:rows]
        N_paths = rows
    elif rows > N_paths:
        print("Warning: memmap rows > number of paths. Truncating memmap rows to paths.")
        rows = N_paths

    use_rows = rows if args.use_first_n is None else min(rows, args.use_first_n)
    print(f"Loaded paths: {N_paths}, memmap rows: {rows}, using first: {use_rows}")

    # load memmap into RAM (convert to float32)
    feats_mm = np.memmap(str(MEMMAP), dtype='float32', mode='r', shape=(rows, feat_dim))
    feats = np.asarray(feats_mm[:use_rows, :], dtype='float32', order='C')
    paths = paths[:use_rows]

    # load and align metadata
    df_aligned = None
    if META and META.exists():
        try:
            df_meta = pd.read_csv(META)
            df_aligned = align_metadata_to_paths(df_meta, paths)
            print("Loaded metadata and aligned: meta rows ->", len(df_meta), "aligned ->", len(df_aligned))
        except Exception as e:
            print("Warning: failed to load meta csv:", e)
            df_aligned = pd.DataFrame([{'image_path': p, 'fname': Path(p).name} for p in paths])
    else:
        df_aligned = pd.DataFrame([{'image_path': p, 'fname': Path(p).name} for p in paths])
        print("No metadata CSV supplied; proceeding with minimal metadata.")

    # ensure certain columns numeric / consistent if exist
    for col in ['tumor_present','tumor_size_bin','laterality','necrosis_present','edema_present','slice_position_bin']:
        if col in df_aligned.columns:
            try:
                df_aligned[col] = pd.to_numeric(df_aligned[col], errors='coerce')
            except:
                pass

    # Optionally restrict to tumor_present==1 for clustering (default = yes, but can be disabled)
    if args.tumor_only and 'tumor_present' in df_aligned.columns:
        mask = df_aligned['tumor_present'].fillna(0).astype(int) == 1
        if mask.sum() == 0:
            print("tumor_only requested but no tumor_present==1 found; clustering full set.")
        else:
            print(f"Filtering to tumor slices: {mask.sum()} / {len(df_aligned)}")
            feats = feats[mask.values]
            paths = [p for i,p in enumerate(paths) if mask.values[i]]
            df_aligned = df_aligned[mask.values].reset_index(drop=True)

    # Standardize features
    scaler = StandardScaler()
    feats_std = scaler.fit_transform(feats)

    # Optional PCA to reduce dimensionality before UMAP
    if args.pca_dims and 0 < args.pca_dims < feats_std.shape[1]:
        pca = PCA(n_components=args.pca_dims, random_state=0)
        feats_pca = pca.fit_transform(feats_std)
        print("PCA reduced to:", feats_pca.shape)
    else:
        feats_pca = feats_std

    # UMAP (clustering embedding)
    umap_cluster = umap.UMAP(n_components=args.umap_components, n_neighbors=args.umap_neighbors,
                             min_dist=args.umap_min_dist, metric='cosine', random_state=42)
    feats_umap = umap_cluster.fit_transform(feats_pca)
    print("UMAP clustering output shape:", feats_umap.shape)

    # HDBSCAN
    clusterer = hdbscan.HDBSCAN(min_cluster_size=args.hdb_min_cluster_size,
                                min_samples=args.hdb_min_samples,
                                metric='euclidean', cluster_selection_method='eom')
    cluster_labels = clusterer.fit_predict(feats_umap).astype(int)
    n_clusters = len(set(cluster_labels)) - (1 if -1 in cluster_labels else 0)
    n_noise = int((cluster_labels == -1).sum())
    print("HDBSCAN -> clusters:", n_clusters, " noise:", n_noise, "/", len(cluster_labels))

    # 2D UMAP for plotting
    umap2 = umap.UMAP(n_components=2, n_neighbors=args.plot_neighbors, min_dist=args.plot_min_dist, metric='cosine', random_state=42)
    vis2d = umap2.fit_transform(feats_pca)

    # assemble output metadata
    out_meta = pd.DataFrame({
        'image_path': paths,
        'cluster': cluster_labels,
        'umap0': vis2d[:,0],
        'umap1': vis2d[:,1]
    })
    # safe concat of aligned metadata (if same length)
    if len(df_aligned) == len(out_meta):
        # drop conflicting columns in df_aligned
        for c in ('cluster','umap0','umap1'):
            if c in df_aligned.columns:
                df_aligned = df_aligned.drop(columns=[c])
        out_meta = pd.concat([out_meta.reset_index(drop=True), df_aligned.reset_index(drop=True)], axis=1)
    else:
        print("Warning: metadata length != embeddings length; metadata not concatenated.")

    # Save clustered metadata
    ts = datetime.now().strftime("%Y%m%d_%H%M%S")
    out_csv = OUTDIR / f"clustered_metadata_full_{ts}.csv"
    out_meta.to_csv(out_csv, index=False)
    print("Saved clustered metadata ->", out_csv)

    # Per-cluster attribute summaries (majority values)
    attrs = ['tumor_size_bin','laterality','necrosis_present','edema_present','slice_position_bin']
    cluster_summary = []
    unique_clusters = sorted(out_meta['cluster'].unique())
    for cl in unique_clusters:
        sub = out_meta[out_meta['cluster'] == cl]
        entry = {'cluster': int(cl), 'count': int(len(sub))}
        for a in attrs:
            val, frac = majority_vote_attr(sub, a)
            entry[f'{a}_maj'] = val
            entry[f'{a}_maj_frac'] = float(frac)
        cluster_summary.append(entry)
    df_summary = pd.DataFrame(cluster_summary)
    summary_csv = OUTDIR / f"cluster_summary_{ts}.csv"
    df_summary.to_csv(summary_csv, index=False)
    print("Saved cluster summary ->", summary_csv)

    # Per-cluster purity for tumor_size_bin (if present)
    if 'tumor_size_bin' in out_meta.columns:
        purity_df = compute_cluster_purity(out_meta, 'tumor_size_bin')
        purity_csv = OUTDIR / f"cluster_purity_tumor_size_bin_{ts}.csv"
        purity_df.to_csv(purity_csv, index=False)
        print("Saved cluster purity ->", purity_csv)

    # 2D plot
    plt.figure(figsize=(12,10), dpi=200)
    cmap = plt.cm.get_cmap('tab20')
    cluster_ids = sorted(unique_clusters)
    color_map = {cl: (0.6,0.6,0.6) if cl==-1 else cmap(i % 20) for i,cl in enumerate(cluster_ids)}
    for cl in cluster_ids:
        sel = out_meta['cluster'] == cl
        plt.scatter(out_meta.loc[sel,'umap0'], out_meta.loc[sel,'umap1'],
                    s=10, alpha=0.8, color=color_map[cl], label=str(cl))
    plt.legend(title='cluster', bbox_to_anchor=(1.02,1), loc='upper left', fontsize='small')
    plt.title('UMAP 2D — clusters')
    plt.xlabel('umap0'); plt.ylabel('umap1')
    plt.tight_layout()
    plot_png = OUTDIR / f"umap_clusters_{ts}.png"
    plt.savefig(plot_png)
    plt.close()
    print("Saved UMAP cluster plot ->", plot_png)

    # ---------------- Build retrieval index (cosine) ----------------
    # Normalize embeddings for cosine similarity (NN with metric='cosine' uses 1 - normalized dot)
    feats_nn = normalize(feats.astype('float32'), axis=1)
    nbrs = NearestNeighbors(n_neighbors=args.k+1, metric='cosine', algorithm='auto').fit(feats_nn)
    # save the fitted index using numpy (small) for later quick reload
    np.save(OUTDIR / f"feats_nn_{ts}.npy", feats_nn)
    import pickle
    with open(OUTDIR / f"nn_index_{ts}.pkl","wb") as fh:
        pickle.dump(nbrs, fh)
    print("Saved NN index and normalized features.")

    # ---------------- Retrieval + tumor-prediction functions ----------------
    def retrieve_topk(query_idx=None, query_embedding=None, k=8):
        """
        Provide top-k retrieval. Either give query_idx (index into feats) or query_embedding (raw vector).
        Returns list of (idx, sim, cluster, path).
        """
        if query_idx is None and query_embedding is None:
            raise ValueError("Provide query_idx or query_embedding.")
        if query_embedding is None:
            q = feats_nn[query_idx:query_idx+1]
        else:
            q = normalize(np.asarray(query_embedding).reshape(1,-1).astype('float32'), axis=1)
        dists, idxs = nbrs.kneighbors(q, n_neighbors=k+1, return_distance=True)
        # convert cosine distance to similarity
        out = []
        for dist, idx in zip(dists[0], idxs[0]):
            sim = 1.0 - float(dist)  # since metric=cosine returns distance in [0,2]
            out.append((int(idx), float(sim), int(out_meta.iloc[idx]['cluster']), out_meta.iloc[idx]['image_path']))
        # if query_idx included itself, drop first
        if query_idx is not None and out and out[0][0] == query_idx:
            out = out[1:k+1]
        else:
            out = out[:k]
        return out

    def predict_tumor_details_from_neighbors(query_idx=None, query_embedding=None, k=16):
        """
        Predict the tumor attributes by combining:
         - cluster-majority (if query assigned to a cluster with majority info)
         - neighbor-majority (top-k neighbors' metadata)
        Return dict of attributes with both votes.
        """
        topk = retrieve_topk(query_idx=query_idx, query_embedding=query_embedding, k=k)
        idxs = [x[0] for x in topk]
        neigh_meta = out_meta.iloc[idxs].reset_index(drop=True)

        preds = {}
        attrs_for_pred = ['tumor_present','tumor_size_bin','laterality','necrosis_present','edema_present','slice_position_bin']
        # neighbor-majority
        for a in attrs_for_pred:
            val, frac = majority_vote_attr(neigh_meta, a)
            preds[f'{a}_neighbor_maj'] = val
            preds[f'{a}_neighbor_maj_frac'] = float(frac)
        # cluster-majority: if query has cluster assigned
        if query_idx is not None:
            q_cluster = int(out_meta.iloc[query_idx]['cluster'])
            cluster_rows = out_meta[out_meta['cluster'] == q_cluster]
            for a in attrs_for_pred:
                val, frac = majority_vote_attr(cluster_rows, a)
                preds[f'{a}_cluster_maj'] = val
                preds[f'{a}_cluster_maj_frac'] = float(frac)
            preds['query_cluster'] = int(q_cluster)
        else:
            preds['query_cluster'] = None
        return preds, neigh_meta

    # Save helper files (out_meta + index info)
    out_meta.to_csv(OUTDIR / f"clustered_metadata_for_retrieval_{ts}.csv", index=False)
    (OUTDIR / "latest_index_info.json").write_text(json.dumps({
        "out_csv": str(out_csv),
        "summary_csv": str(summary_csv),
        "purity_csv": str(purity_csv) if 'purity_csv' in locals() else None,
        "plot": str(plot_png),
        "nn_index": str(OUTDIR / f"nn_index_{ts}.pkl"),
        "feats_nn": str(OUTDIR / f"feats_nn_{ts}.npy"),
        "timestamp": ts
    }, indent=2))

    # Quick interactive prints for first 5 queries (if requested)
    if args.demo:
        print("\nDemo: first 5 queries top-k and tumor-prediction (neighbor + cluster votes)")
        for qi in range(min(5, len(feats))):
            topk = retrieve_topk(query_idx=qi, k=args.k)
            print(f"\nQuery idx {qi} path: {out_meta.iloc[qi]['image_path']} cluster={out_meta.iloc[qi]['cluster']}")
            for rnk, (idx, sim, cl, path) in enumerate(topk, start=1):
                print(f"  {rnk:2d}: idx={idx:5d} sim={sim:.4f} cluster={cl} path={path}")
            preds, neigh_meta = predict_tumor_details_from_neighbors(query_idx=qi, k=16)
            print("  Preds (neighbor_majority / cluster_majority):")
            for key in sorted([k for k in preds.keys() if ('_maj' in k)]):
                print(f"    {key}: {preds[key]}")
    print("\nPipeline done. Time elapsed: %.1f seconds" % (time.time()-t0))

    # Return objects for programmatic use (only useful when calling main() from another module)
    return {
        'out_meta': out_meta,
        'cluster_summary': df_summary,
        'nn': nbrs,
        'feats_nn': feats_nn,
        'retrieve_topk': retrieve_topk,
        'predict_tumor_details': predict_tumor_details_from_neighbors,
        'outdir': OUTDIR
    }


# ---------------- CLI ----------------
if __name__ == '__main__':
    parser = argparse.ArgumentParser(description="Cluster embeddings and build retrieval + tumor-detail predictor")
    parser.add_argument('--memmap', required=True, help="memmap file (.memmap) of embeddings")
    parser.add_argument('--paths', required=True, help="paths file (one image path per line)")
    parser.add_argument('--meta', required=False, help="metadata CSV (optional)")
    parser.add_argument('--outdir', required=False, help="output directory")
    parser.add_argument('--use_first_n', type=int, default=None, help="use first N rows (fast tests)")
    parser.add_argument('--pca_dims', type=int, default=50, help="PCA dims before UMAP (set 0 to skip)")
    parser.add_argument('--umap_neighbors', type=int, default=60)
    parser.add_argument('--umap_min_dist', type=float, default=0.0)
    parser.add_argument('--umap_components', type=int, default=32)
    parser.add_argument('--hdb_min_cluster_size', type=int, default=20)
    parser.add_argument('--hdb_min_samples', type=int, default=5)
    parser.add_argument('--plot_neighbors', type=int, default=50)
    parser.add_argument('--plot_min_dist', type=float, default=0.0)
    parser.add_argument('--k', type=int, default=8, help="top-k retrieval default")
    parser.add_argument('--tumor_only', action='store_true', help="cluster only tumor_present==1 slices if metadata has that column")
    parser.add_argument('--demo', action='store_true', help="print demo retrievals for first 5 queries")
    args = parser.parse_args()
    main(args)
