import os
from pathlib import Path
import numpy as np
import pandas as pd
import joblib

from sklearn.preprocessing import StandardScaler
from sklearn.decomposition import PCA
from sklearn.cluster import KMeans, DBSCAN
from sklearn.mixture import GaussianMixture
from sklearn.metrics import silhouette_score, davies_bouldin_score

import umap
import matplotlib.pyplot as plt

# ---------------- CONFIG ----------------
METADATA_CSV = Path(r"/Users/sowmyaalamuri/Desktop/Capstoneproject /brats_slices_224/index_with_tumor_meta.csv")
PIPELINE_OUT = METADATA_CSV.parent / "pipeline_output"
MMAP_FILE = PIPELINE_OUT / "feats_resnet50_full.memmap"

OUT_DIR = PIPELINE_OUT / "clustering"
OUT_DIR.mkdir(parents=True, exist_ok=True)

FEAT_DIM = 2048          # from your extraction code
PCA_DIMS = 50            # can tune [20, 50, 100]
KM_K = 4                 # number of clusters for KMeans & GMM
COORD_WEIGHT = 1.0       # >1 = more spatial emphasis, 0 = ignore coords
DBSCAN_MIN_SAMPLES = 8
DBSCAN_EPS = 0.6         # will tune later with k-distance plot

# ---------------- HELPERS ----------------
def build_coords(df_sub: pd.DataFrame) -> np.ndarray:
    """
    Build 3D-ish coords (x,y,z) from your metadata:
      - z = slice_position_norm
      - x = laterality encoded (left/mid/right)
      - y = dummy 0.5 (we don't have real y)
    Output shape: (n_samples, 3), normalized ~[0,1]
    """
    n = len(df_sub)
    coords = np.zeros((n, 3), dtype=float)

    # z: normalized slice position along superior-inferior axis
    if "slice_position_norm" in df_sub.columns:
        coords[:, 2] = df_sub["slice_position_norm"].fillna(0.0).values
    else:
        coords[:, 2] = 0.5  # fallback

    # x: laterality
    mapping = {
        "left": 0.25,
        "right": 0.75,
        "midline_or_bilateral": 0.5,
        "none": 0.5
    }
    if "laterality" in df_sub.columns:
        coords[:, 0] = df_sub["laterality"].fillna("none").map(
            lambda x: mapping.get(x, 0.5)
        ).values
    else:
        coords[:, 0] = 0.5

    # y: unknown → center
    coords[:, 1] = 0.5

    return np.clip(coords, 0.0, 1.0)


def eval_labels(Xproj, labels, name):
    res = {"algo": name}
    u = set(labels)
    if len(u) <= 1:
        res.update({"silhouette": None, "davies_bouldin": None, "n_clusters": len(u)})
        return res
    try:
        res["silhouette"] = float(silhouette_score(Xproj, labels))
    except Exception:
        res["silhouette"] = None
    try:
        res["davies_bouldin"] = float(davies_bouldin_score(Xproj, labels))
    except Exception:
        res["davies_bouldin"] = None
    res["n_clusters"] = len(u - {-1}) if -1 in u else len(u)
    return res


def plot_umap(Xp, labels, title, path):
    reducer = umap.UMAP(n_components=2, random_state=42)
    z = reducer.fit_transform(Xp)
    plt.figure(figsize=(6, 5))
    sc = plt.scatter(z[:, 0], z[:, 1], c=labels, s=5)
    plt.title(title)
    plt.tight_layout()
    plt.savefig(path, dpi=150)
    plt.close()


def plot_k_distance(Xp, k, path):
    from sklearn.neighbors import NearestNeighbors
    nbrs = NearestNeighbors(n_neighbors=k).fit(Xp)
    distances, _ = nbrs.kneighbors(Xp)
    d_k = np.sort(distances[:, k-1])
    plt.figure(figsize=(6, 3))
    plt.plot(d_k)
    plt.xlabel("Points sorted")
    plt.ylabel(f"{k}-NN distance")
    plt.title("k-distance plot for DBSCAN eps")
    plt.tight_layout()
    plt.savefig(path, dpi=150)
    plt.close()


# ---------------- MAIN ----------------
def main():
    # 1) Load metadata
    df = pd.read_csv(METADATA_CSV)
    print("Total rows in CSV:", len(df))

    # 2) Choose what to cluster:
    #    a) only tumor slices
    df_tumor = df[df["tumor_present"] == 1].copy()
    #    keep mapping back to original index
    df_tumor["orig_idx"] = df_tumor.index.values
    df_tumor = df_tumor.reset_index(drop=True)

    print("Tumor slices:", len(df_tumor))

    # 3) Load memmap features aligned with full CSV
    N_full = len(df)
    feats_full = np.memmap(
        MMAP_FILE,
        dtype="float32",
        mode="r",
        shape=(N_full, FEAT_DIM)
    )
    # select only tumor rows
    deep_feats = feats_full[df_tumor["orig_idx"].values]
    print("Deep features shape (tumor only):", deep_feats.shape)

    # 4) Build coords (laterality + slice position)
    coords = build_coords(df_tumor)
    coords_weighted = coords * COORD_WEIGHT
    print("Coords shape:", coords.shape)

    # 5) Compose final feature vector for clustering
    X = np.hstack([deep_feats, coords_weighted])
    print("Combined feature shape:", X.shape)

    # 6) Standardize + PCA
    scaler = StandardScaler()
    Xs = scaler.fit_transform(X)

    pca = PCA(
        n_components=min(PCA_DIMS, Xs.shape[1]),
        random_state=42
    )
    Xp = pca.fit_transform(Xs)
    print("After PCA shape:", Xp.shape)

    joblib.dump(
        {"scaler": scaler, "pca": pca},
        OUT_DIR / "scaler_pca.joblib"
    )

    # 7) KMeans
    print(f"Running KMeans (k={KM_K})...")
    km = KMeans(n_clusters=KM_K, random_state=42, n_init=10)
    km_labels = km.fit_predict(Xp)
    df_tumor["cluster_kmeans"] = km_labels
    joblib.dump(km, OUT_DIR / "kmeans.joblib")

    # 8) GMM
    print(f"Running GMM (k={KM_K})...")
    gmm = GaussianMixture(
        n_components=KM_K,
        covariance_type="full",
        random_state=42
    )
    gmm_labels = gmm.fit_predict(Xp)
    df_tumor["cluster_gmm"] = gmm_labels
    joblib.dump(gmm, OUT_DIR / "gmm.joblib")

    # 9) DBSCAN (with k-distance plot for tuning eps)
    print("Plotting k-distance for DBSCAN tuning...")
    plot_k_distance(Xp, DBSCAN_MIN_SAMPLES, OUT_DIR / "k_distance.png")

    print(f"Running DBSCAN (eps={DBSCAN_EPS}, min_samples={DBSCAN_MIN_SAMPLES})...")
    db = DBSCAN(eps=DBSCAN_EPS, min_samples=DBSCAN_MIN_SAMPLES)
    db_labels = db.fit_predict(Xp)
    df_tumor["cluster_dbscan"] = db_labels

    # 10) Evaluation
    results = []
    for name, labs in [
        ("kmeans", km_labels),
        ("gmm", gmm_labels),
        ("dbscan", db_labels),
    ]:
        results.append(eval_labels(Xp, labs, name))

    res_df = pd.DataFrame(results)
    res_df.to_csv(OUT_DIR / "clustering_scores_tumor_only.csv", index=False)
    print("\nClustering scores:")
    print(res_df)

    # 11) UMAP visualizations
    plot_umap(Xp, km_labels, "UMAP - KMeans (tumor only)", OUT_DIR / "umap_kmeans_tumor.png")
    plot_umap(Xp, gmm_labels, "UMAP - GMM (tumor only)", OUT_DIR / "umap_gmm_tumor.png")
    plot_umap(Xp, db_labels, "UMAP - DBSCAN (tumor only)", OUT_DIR / "umap_dbscan_tumor.png")
    print("Saved UMAP plots to:", OUT_DIR)

    # 12) Write clusters back into FULL CSV (non-tumor rows get NaN)
    df["cluster_kmeans"] = np.nan
    df["cluster_gmm"] = np.nan
    df["cluster_dbscan"] = np.nan

    df.loc[df_tumor["orig_idx"], "cluster_kmeans"] = df_tumor["cluster_kmeans"].values
    df.loc[df_tumor["orig_idx"], "cluster_gmm"] = df_tumor["cluster_gmm"].values
    df.loc[df_tumor["orig_idx"], "cluster_dbscan"] = df_tumor["cluster_dbscan"].values

    # Save new CSV
    out_csv = METADATA_CSV.parent / "index_with_tumor_clusters.csv"
    df.to_csv(out_csv, index=False)
    print("\nSaved CSV with cluster labels:", out_csv)

    # Optional: save PCA embeddings & labels
    np.save(OUT_DIR / "Xp_tumor.npy", Xp)
    np.save(OUT_DIR / "labels_kmeans_tumor.npy", km_labels)
    np.save(OUT_DIR / "labels_gmm_tumor.npy", gmm_labels)
    np.save(OUT_DIR / "labels_dbscan_tumor.npy", db_labels)

    print("\nDone.")

if __name__ == "__main__":
    main()
