import os
import numpy as np
import pandas as pd
from PIL import Image

from torchvision import transforms, models
import torch, torch.nn as nn, torch.nn.functional as F
from torch.utils.data import Dataset, DataLoader
from tqdm import tqdm

# ----------------- CONFIG (MATCH TRAINING) -----------------
TRAIN_INDEX = r"/Users/sowmyaalamuri/Desktop/Capstone project /brats_slices_224/index.csv"
BASE_DIR    = r"/Users/sowmyaalamuri/Desktop/Capstone project /brats_slices_224"
OUT_DIR     = os.path.join(BASE_DIR, "output")
MODEL_PATH  = os.path.join(OUT_DIR, "resnet50_supcon_braTs_mps.pth")

EMBEDDING_DIM = 128
BATCH_SIZE    = 16   # adjust if MPS complains

os.makedirs(OUT_DIR, exist_ok=True)

# ----------------- DEVICE -----------------
if torch.cuda.is_available():
    device = torch.device('cuda')
elif torch.backends.mps.is_available():
    device = torch.device('mps')
else:
    device = torch.device('cpu')

print(f"Using device for embedding: {device}")

# ----------------- MODEL (same as training) -----------------
class MetricLearningModel(nn.Module):
    def __init__(self, output_dim=EMBEDDING_DIM):
        super().__init__()
        self.encoder = models.resnet50(weights=None)
        num_ftrs = self.encoder.fc.in_features
        self.encoder.fc = nn.Identity()
        self.projection_head = nn.Sequential(
            nn.Linear(num_ftrs, 512),
            nn.ReLU(inplace=True),
            nn.Linear(512, output_dim)
        )

    def forward(self, x):
        h = self.encoder(x)
        z = self.projection_head(h)
        z = F.normalize(z, dim=1)
        return z

model = MetricLearningModel(output_dim=EMBEDDING_DIM)
state = torch.load(MODEL_PATH, map_location=device)
model.load_state_dict(state)
model.to(device)
model.eval()

print(f"Loaded trained model from: {MODEL_PATH}")

# ----------------- TRANSFORMS (same as training) -----------------
transform = transforms.Compose([
    transforms.Resize((160, 160)),   # must match training
    transforms.ToTensor(),
    transforms.Normalize(
        mean=[0.485, 0.456, 0.406],
        std=[0.229, 0.224, 0.225]
    )
])

# ----------------- LABELS: volume-based (same as training) -----------------
def extract_volume_id(path):
    base = os.path.basename(path)
    if "_slice_" in base:
        return base.split("_slice_")[0]
    else:
        return os.path.splitext(base)[0]

class EmbeddingDataset(Dataset):
    def __init__(self, df, transform):
        raw_paths = df["image_path"].tolist()
        self.paths = [os.path.join(BASE_DIR, os.path.basename(p)) for p in raw_paths]
        self.volume_ids = df["h5_file"].apply(extract_volume_id).tolist()
        self.labels = df["label"].tolist()
        self.transform = transform

    def __len__(self):
        return len(self.paths)

    def __getitem__(self, idx):
        p = self.paths[idx]
        img = Image.open(p).convert("RGB")
        return self.transform(img), self.labels[idx], self.paths[idx], self.volume_ids[idx]

# ----------------- LOAD FULL DATA -----------------
df_full = pd.read_csv(TRAIN_INDEX)

# IMPORTANT: recompute labels the same way as training, in case index.csv changes
df_full["volume_id"] = df_full["h5_file"].apply(extract_volume_id)
df_full["label"] = df_full["volume_id"].astype("category").cat.codes

dataset = EmbeddingDataset(df_full, transform)

loader = DataLoader(
    dataset,
    batch_size=BATCH_SIZE,
    shuffle=False,
    num_workers=0,
    pin_memory=False
)

num_samples = len(dataset)
print(f"Total images to embed: {num_samples}")

# ----------------- EMBEDDING LOOP -----------------
all_embeddings = np.zeros((num_samples, EMBEDDING_DIM), dtype=np.float32)
all_labels     = []
all_paths      = []
all_volumes    = []

idx = 0
with torch.no_grad():
    for imgs, labels, paths, vols in tqdm(loader, desc="Embedding images"):
        imgs = imgs.to(device)
        emb = model(imgs)                  # (batch, 128)
        emb = emb.cpu().numpy()

        bsz = emb.shape[0]
        all_embeddings[idx:idx+bsz] = emb
        all_labels.extend(labels)
        all_paths.extend(paths)
        all_volumes.extend(vols)
        idx += bsz

# ----------------- SAVE EMBEDDINGS -----------------
emb_path  = os.path.join(OUT_DIR, "embeddings.npy")
meta_path = os.path.join(OUT_DIR, "embeddings_meta.csv")

np.save(emb_path, all_embeddings)
meta_df = pd.DataFrame({
    "image_path": all_paths,
    "volume_id": all_volumes,
    "label": all_labels
})
meta_df.to_csv(meta_path, index=False)

print(f"\nSaved embeddings to: {emb_path}")
print(f"Saved metadata to:    {meta_path}")
