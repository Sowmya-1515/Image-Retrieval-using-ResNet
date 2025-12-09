import os, time, numpy as np, pandas as pd
from PIL import Image
from torchvision import transforms, models
import torch, torch.nn as nn, torch.nn.functional as F
from torch.utils.data import Dataset, DataLoader
from tqdm import tqdm
from pytorch_metric_learning import losses, miners
import torch.optim as optim
import random

# Set a random seed for reproducibility
random.seed(42)
torch.manual_seed(42)
np.random.seed(42)

# --- Configuration (FULL DATASET & NEW OUTPUT NAME) ---
TRAIN_INDEX = r"/Users/sowmyaalamuri/Desktop/Capstone project /brats_slices_224/index.csv"
OUT_DIR = r"/Users/sowmyaalamuri/Desktop/Capstone project /brats_slices_224/output"
os.makedirs(OUT_DIR, exist_ok=True)


# NOTE: You MUST update the paths above to match your MacBook directory structure.

EMBEDDING_DIM = 128
num_epochs = 10 # FULL 10 EPOCHS
MODEL_SAVE_PATH = os.path.join(OUT_DIR, "resnet50_supcon_braTs_full_gpu.pth") 

# --- Model Definition and GPU Check ---
class MetricLearningModel(nn.Module):
    def __init__(self, output_dim=EMBEDDING_DIM):
        super().__init__()
        self.encoder = models.resnet50(weights=models.ResNet50_Weights.IMAGENET1K_V1)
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

# Check for GPU (CUDA for NVIDIA, MPS for Apple Silicon)
if torch.cuda.is_available():
    device = torch.device('cuda')
elif torch.backends.mps.is_available():
    device = torch.device('mps')
else:
    device = torch.device('cpu')

print(f"Using device: {device}")

# --- Data Definition ---
transform = transforms.Compose([
    transforms.Resize((224,224)),
    transforms.ToTensor(),
    transforms.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225]) 
])

class LabeledContrastiveDataset(Dataset):
    def __init__(self, df, transform):
        self.paths = df['local_path'].tolist()
        self.labels = torch.tensor(df['label'].tolist()).long() 
        self.transform = transform
    def __len__(self): return len(self.paths)
    def __getitem__(self, i):
        p = self.paths[i]
        img = Image.open(p).convert('RGB')
        return self.transform(img), self.labels[i]

# --- Data Loading and Splitting (Using the FULL index) ---
df_full = pd.read_csv(TRAIN_INDEX)

# Split data into Train (80%) and Validation (20%)
train_split = df_full.sample(frac=0.8, random_state=42)
val_split = df_full.drop(train_split.index)

train_ds = LabeledContrastiveDataset(train_split, transform)
train_loader = DataLoader(train_ds, batch_size=128, shuffle=True, num_workers=4, pin_memory=True)

print(f"Total Samples (Full Index): {len(df_full)}")
print(f"Training Samples (80%): {len(train_split)}")

# --- Training Loop Setup ---
model = MetricLearningModel(output_dim=EMBEDDING_DIM).to(device)
loss_func = losses.SupConLoss(temperature=0.07) 
miner = miners.TripletMarginMiner(margin=0.2, type_of_triplets="hard") 
optimizer = optim.Adam(model.parameters(), lr=1e-4)
model.train()

print(f"\nStarting FINAL GPU Training for {num_epochs} epochs...")
t_start = time.time()

for epoch in range(num_epochs):
    running_loss = 0.0
    for inputs, labels in tqdm(train_loader, desc=f"Epoch {epoch+1}"):
        inputs, labels = inputs.to(device), labels.to(device)
        optimizer.zero_grad()
        embeddings = model(inputs) 
        
        try:
            hard_tuples = miner(embeddings, labels)
            loss = loss_func(embeddings, labels, hard_tuples)
            loss.backward()
            optimizer.step()
            running_loss += loss.item()
        except:
            pass 

    epoch_loss = running_loss / len(train_loader)
    print(f"Epoch {epoch+1} Loss: {epoch_loss:.4f}")

t_end = time.time()

# Save the trained model
torch.save(model.state_dict(), MODEL_SAVE_PATH)
print(f"\nFINAL GPU Training complete in {round((t_end - t_start) / 60, 2)} minutes.")
print(f"Model weights saved to: {MODEL_SAVE_PATH}")