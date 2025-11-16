import os
import torch
import shutil
import random
from glob import glob
from torchvision import transforms
from PIL import Image
from torch.utils.data import Dataset

# ✅ Save model checkpoint
def save_checkpoint(model, optimizer, epoch, path="checkpoint.pth"):
    torch.save({
        'epoch': epoch,
        'model_state_dict': model.state_dict(),
        'optimizer_state_dict': optimizer.state_dict()
    }, path)
    print(f"✅ Saved checkpoint at {path}")

# ✅ Load model checkpoint
def load_checkpoint(model, optimizer, path="checkpoint.pth"):
    checkpoint = torch.load(path)
    model.load_state_dict(checkpoint['model_state_dict'])
    optimizer.load_state_dict(checkpoint['optimizer_state_dict'])
    print(f"✅ Loaded checkpoint from {path}")
    return checkpoint['epoch']

# ✅ Split dataset into train/test
def split_dataset(root_dir, train_ratio=0.8):
    class_dirs = glob(os.path.join(root_dir, '*'))
    train, test = [], []

    for cls in class_dirs:
        videos = glob(os.path.join(cls, '*.avi'))
        random.shuffle(videos)
        split = int(len(videos) * train_ratio)
        train += videos[:split]
        test += videos[split:]

    return train, test

# ✅ Load video frames (optional function if using image sequences)
def load_frames_from_dir(frame_dir, seq_len=10, transform=None):
    frames = sorted(glob(os.path.join(frame_dir, "*.jpg")))

    if len(frames) < seq_len:
        frames += [frames[-1]] * (seq_len - len(frames))  # pad

    frames = frames[:seq_len]
    images = [transform(Image.open(f).convert("RGB")) for f in frames]
    return torch.stack(images)  # (T, C, H, W)

# ✅ Video dataset for .pt tensors
class VideoDataset(Dataset):
    def __init__(self, sequences, labels, seq_len=10, transform=None):
        self.sequences = sequences
        self.labels = labels
        self.seq_len = seq_len
        self.transform = transform

    def __len__(self):
        return len(self.sequences)

    def __getitem__(self, idx):
        sequence_path = self.sequences[idx]

        if isinstance(sequence_path, str):
            tensor = torch.load(sequence_path)  # shape: (T, C, H, W)
        else:
            tensor = sequence_path  # Already a tensor

        label = self.labels[idx]
        return tensor, label
import cv2
import numpy as np

def video_to_tensor(video_path, seq_len=10, transform=None, resize=(224, 224), frame_skip=1):
    cap = cv2.VideoCapture(video_path)
    frames = []
    total_frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
    frame_interval = max(1, total_frames // seq_len)

    transform = transform or transforms.Compose([
        transforms.Resize(resize),
        transforms.ToTensor(),
        transforms.Normalize(mean=[0.485, 0.456, 0.406],
                             std=[0.229, 0.224, 0.225])
    ])

    count = 0
    while len(frames) < seq_len and cap.isOpened():
        ret, frame = cap.read()
        if not ret:
            break
        if count % frame_interval == 0:
            img = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
            img_pil = Image.fromarray(img)
            tensor = transform(img_pil)
            frames.append(tensor)
        count += 1

    cap.release()

    if len(frames) < seq_len:
        frames += [frames[-1]] * (seq_len - len(frames))  # pad last frame

    video_tensor = torch.stack(frames)  # (T, C, H, W)
    return video_tensor
