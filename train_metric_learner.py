import torch
import torch.nn as nn
from torch.utils.data import DataLoader
import torchvision.models as models
import numpy as np
import time
from tqdm import tqdm

# --- Import Custom Classes (Assume these are saved or defined above) ---
# NOTE: You MUST paste the BraTSSliceDataset class definition here or import it.
# NOTE: The BraTSSliceDataset MUST return (image, label, index).
from your_data_loader_file import BraTSSliceDataset 
# If you didn't save it, define the class from the previous response here.

# --- Metric Learning Libraries ---
from pytorch_metric_learning import miners, losses, testers
from pytorch_metric_learning.utils.accuracy_calculator import AccuracyCalculator

# --- CONFIGURATION ---
INDEX_CSV = "/Users/sowmyaalamuri/Desktop/Capstone project /brats_slices_224/index_with_tumor_meta.csv"
BASE_H5_DIR = "/Users/sowmyaalamuri/Downloads/archive (1)/BraTS2020_training_data/content/data"
BATCH_SIZE = 64
EMBEDDING_DIM = 128
NUM_EPOCHS = 20
LEARNING_RATE = 1e-4

# --- 1. MODEL DEFINITION (4-Channel ResNet) ---

def get_4ch_resnet_embedding_model(embedding_dim, pretrained=True):
    """Loads ResNet-50 and modifies it for 4-channel input and embedding output."""
    model = models.resnet50(weights=models.ResNet50_Weights.DEFAULT if pretrained else None)

    # 1. Modify Conv1 for 4 input channels
    original_conv1 = model.conv1
    model.conv1 = nn.Conv2d(
        in_channels=4, 
        out_channels=original_conv1.out_channels,
        kernel_size=original_conv1.kernel_size,
        stride=original_conv1.stride,
        padding=original_conv1.padding,
        bias=original_conv1.bias
    )
    
    # Initialize the new 4th channel weights if using pretrained weights
    if pretrained:
        new_weights = model.conv1.weight.data.clone()
        new_weights[:, :3, :, :] = original_conv1.weight.data
        nn.init.kaiming_normal_(new_weights[:, 3:4, :, :], mode='fan_out', nonlinearity='relu')
        model.conv1.weight.data = new_weights
        
    # 2. Replace FC layer with a Linear layer for the embedding output
    num_ftrs = model.fc.in_features
    model.fc = nn.Linear(num_ftrs, embedding_dim) 
    
    return model

# --- 2. MAIN TRAINING FUNCTION ---

def train_metric_learner():
    device = torch.device("cuda" if torch.cuda.is_available() else "mps" if torch.backends.mps.is_available() else "cpu")
    print(f"Using device: {device}")

    # Load Data (Using a single dataset for simplicity, you should split into train/val)
    dataset = BraTSSliceDataset(INDEX_CSV, BASE_H5_DIR)
    dataloader = DataLoader(dataset, batch_size=BATCH_SIZE, shuffle=True, num_workers=2)

    # Load Model
    model = get_4ch_resnet_embedding_model(EMBEDDING_DIM, pretrained=True).to(device)

    # Optimizer
    optimizer = torch.optim.Adam(model.parameters(), lr=LEARNING_RATE)

    # --- Metric Learning Components ---
    # 1. Miner: Selects the hardest triplets in the batch
    miner = miners.TripletMarginMiner(
        margin=0.2, 
        type_of_triplets="hard" # Focuses on difficult examples for robustness
    )
    # 2. Loss: Computes the triplet loss on the indices provided by the miner
    loss_func = losses.TripletMarginLoss(margin=0.2) 

    # --- Training Loop ---
    print(f"\nStarting training for {NUM_EPOCHS} epochs...")
    model.train()
    
    for epoch in range(NUM_EPOCHS):
        total_loss = 0
        start_time = time.time()
        
        for batch_idx, (images, labels, _) in enumerate(tqdm(dataloader, desc=f"Epoch {epoch+1}/{NUM_EPOCHS}")):
            images, labels = images.to(device), labels.to(device)

            optimizer.zero_grad()
            
            # 1. Forward Pass: Get Embeddings
            embeddings = model(images) 
            
            # 2. Mine Hard Triplets
            hard_triplets = miner(embeddings, labels)
            
            # 3. Compute Loss on Hard Triplets
            loss = loss_func(embeddings, labels, hard_triplets)

            # 4. Backward Pass and Optimization
            loss.backward()
            optimizer.step()
            
            total_loss += loss.item()

        avg_loss = total_loss / len(dataloader)
        end_time = time.time()
        print(f"\nEpoch {epoch+1} finished. Avg Loss: {avg_loss:.4f} | Time: {end_time - start_time:.1f}s")
        
    # Save the final trained model
    model_path = f"resnet50_4ch_metric_learner_dim{EMBEDDING_DIM}.pth"
    torch.save(model.state_dict(), model_path)
    print(f"\nTraining complete. Model saved to {model_path}")
    
# --- Execution ---
if __name__ == "__main__":
    train_metric_learner()