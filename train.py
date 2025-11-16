import os
import time
import torch
import torch.nn as nn
from torch.utils.data import DataLoader
from model import ActionRecognitionModel
from utils import VideoDataset
from glob import glob

# ========== Config ==========
data_root = "C:/Users/HP/Desktop/action-recognition/processed_balanced"  # Full path to balanced folder
num_epochs = 5
batch_size = 10
learning_rate = 1e-4
device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
# =============================

# === Load sequence paths and generate labels ===
label_map = {}  # e.g., {"Archery": 0, "Basketball": 1, ...}
sequences, labels = [], []

# Loop through each class folder
for class_name in sorted(os.listdir(data_root)):
    class_path = os.path.join(data_root, class_name)
    if not os.path.isdir(class_path):
        continue

    if class_name not in label_map:
        label_map[class_name] = len(label_map)

    pt_files = sorted(glob(os.path.join(class_path, "*.pt")))
    for pt_file in pt_files:
        sequences.append(pt_file)
        labels.append(label_map[class_name])

print("✅ Class-to-index mapping:", label_map)
print(f"📦 Total sequences loaded: {len(sequences)}")

# === Sanity check ===
if len(sequences) == 0:
    raise ValueError("❌ No training samples found! Please check your dataset path and structure.")

# === Dataset and DataLoader ===
dataset = VideoDataset(sequences, labels)
dataloader = DataLoader(dataset, batch_size=batch_size, shuffle=True)

# === Model, Loss, Optimizer ===
model = ActionRecognitionModel(num_classes=len(label_map)).to(device)
criterion = nn.CrossEntropyLoss()
optimizer = torch.optim.Adam(model.parameters(), lr=learning_rate)

# === Global Timer Start ===
total_start_time = time.time()

# ========== Training ==========
for epoch in range(num_epochs):
    epoch_start = time.time()
    running_loss = 0.0

    for step, (sequences_batch, labels_batch) in enumerate(dataloader):
        sequences_batch = sequences_batch.to(device)
        labels_batch = labels_batch.to(device)

        outputs = model(sequences_batch)
        loss = criterion(outputs, labels_batch)

        optimizer.zero_grad()
        loss.backward()
        optimizer.step()

        running_loss += loss.item()

        if (step + 1) % 10 == 0 or (step + 1) == len(dataloader):
            print(f"Epoch {epoch+1}/{num_epochs}, Step {step+1}/{len(dataloader)}, Loss: {loss.item():.4f}")

    epoch_end = time.time()
    epoch_time = epoch_end - epoch_start
    print(f"✅ Epoch {epoch+1} completed in {epoch_time:.2f} seconds ({epoch_time/60:.2f} mins)")

# === Global Timer End ===
total_end_time = time.time()
total_duration = total_end_time - total_start_time
print(f"\n🎉 Training completed in {total_duration:.2f} seconds ({total_duration/60:.2f} minutes)")

# === Save trained model ===
torch.save({
    'model_state_dict': model.state_dict(),
    'label_map': label_map
}, "trained_model.pth")

print("✅ Model saved to trained_model.pth")
