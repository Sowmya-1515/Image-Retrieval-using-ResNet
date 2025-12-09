import os
import numpy as np
import pandas as pd

# ----------------- CONFIG -----------------
BASE_DIR = r"/Users/sowmyaalamuri/Desktop/Capstone project /brats_slices_224"
OUT_DIR  = os.path.join(BASE_DIR, "output")

emb_path  = os.path.join(OUT_DIR, "embeddings.npy")
meta_path = os.path.join(OUT_DIR, "embeddings_meta.csv")

TOP_K = 5   # how many similar images to retrieve

# ----------------- LOAD -----------------
embeddings = np.load(emb_path)        # shape: (N, 128)
meta_df    = pd.read_csv(meta_path)   # has image_path, label

print(f"Loaded embeddings: {embeddings.shape}")
print(f"Loaded metadata rows: {len(meta_df)}")

# just to be safe, normalize again
eps = 1e-8
norms = np.linalg.norm(embeddings, axis=1, keepdims=True)
embeddings_norm = embeddings / (norms + eps)

def retrieve_by_index(query_idx, top_k=TOP_K):
    """
    query_idx: integer index into embeddings/meta_df
    """
    query_emb = embeddings_norm[query_idx]   # (128,)
    # cosine similarity: dot product since embeddings are normalized
    sims = embeddings_norm @ query_emb      # (N,)

    # sort by similarity descending
    ranked_indices = np.argsort(-sims)

    print(f"\nQuery index: {query_idx}")
    print(f"Query image: {meta_df.iloc[query_idx]['image_path']}")
    print(f"Query label: {meta_df.iloc[query_idx]['label']}")

    print(f"\nTop-{top_k} similar images:")
    count = 0
    for idx in ranked_indices:
        if idx == query_idx:
            continue  # skip itself
        row = meta_df.iloc[idx]
        print(f"  idx={idx:5d} | sim={sims[idx]:.4f} | label={row['label']} | path={row['image_path']}")
        count += 1
        if count >= top_k:
            break

# ----------------- EXAMPLE USAGE -----------------
if __name__ == "__main__":
    # try with any valid index, e.g. 0 or 10 or 123
    retrieve_by_index(0, top_k=5)
