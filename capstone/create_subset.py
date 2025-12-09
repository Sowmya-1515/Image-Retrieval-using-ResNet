import numpy as np
from pathlib import Path

full_mm = Path("/Users/sowmyaalamuri/Desktop/Capstoneproject /brats_slices_224/pipeline_output/feats_resnet50_full.memmap")
paths_file = Path("/Users/sowmyaalamuri/Desktop/Capstoneproject /brats_slices_224/pipeline_output_fast/paths_subset.txt")
out_mm = Path("/Users/sowmyaalamuri/Desktop/Capstoneproject /brats_slices_224/pipeline_output_fast/feats_resnet50_subset_fixed.memmap")

# Load paths to infer correct subset size
paths = [p.strip() for p in paths_file.read_text().splitlines() if p.strip()]
M = len(paths)
feat_dim = 2048

print("Subset paths count (M):", M)

# Infer total rows in full memmap
full_bytes = full_mm.stat().st_size
N = full_bytes // (4 * feat_dim)
print("Full memmap rows (N):", N)

# Load full memmap
full = np.memmap(str(full_mm), dtype='float32', mode='r', shape=(N, feat_dim))

# Create clean subset memmap with exact M rows
subset = np.memmap(str(out_mm), dtype='float32', mode='w+', shape=(M, feat_dim))

subset[:] = full[:M]  # copy exactly the first M embeddings
subset.flush()

print("Created fixed subset memmap:", out_mm)
print("Rows in fixed memmap:", M)
