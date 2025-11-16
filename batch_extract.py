import os
import torch
from glob import glob
from torchvision import transforms
from PIL import Image
from extract_frames import extract_frames  # keeps your existing frame extractor

# ========== CONFIG ==========
root_dir = "dataset/UCF-101"
frames_root = "frames"
sequence_root = "processed"
sequence_length = 10
resize_size = (224, 224)
# =============================

transform = transforms.Compose([
    transforms.Resize(resize_size),
    transforms.ToTensor()
])

def load_sequence(frame_paths):
    frames = [transform(Image.open(f).convert("RGB")) for f in frame_paths]
    return torch.stack(frames)  # shape: [seq_len, 3, H, W]

# Step 1: Extract Frames
for class_dir in glob(os.path.join(root_dir, '*')):
    class_name = os.path.basename(class_dir)
    for video_path in glob(os.path.join(class_dir, "*.avi")):
        video_name = os.path.splitext(os.path.basename(video_path))[0]
        output_folder = os.path.join(frames_root, class_name, video_name)

        if not os.path.exists(output_folder):
            print(f"Extracting frames from: {video_path}")
            extract_frames(video_path, output_folder)

# Step 2: Batch Frames into Sequences
for class_folder in glob(os.path.join(frames_root, '*')):
    class_name = os.path.basename(class_folder)
    for video_folder in glob(os.path.join(class_folder, '*')):
        frame_paths = sorted(glob(os.path.join(video_folder, "*.jpg")))
        total_frames = len(frame_paths)
        print(f"Found {total_frames} frames in {video_folder}")

        if total_frames < sequence_length:
            print(f"Skipping (too few frames): {video_folder}")
            continue

        save_dir = os.path.join(sequence_root, class_name)
        os.makedirs(save_dir, exist_ok=True)

        for i in range(0, total_frames - sequence_length + 1, sequence_length):
            sequence_frames = frame_paths[i:i+sequence_length]
            tensor_seq = load_sequence(sequence_frames)

            seq_name = os.path.basename(video_folder) + f"_seq_{i//sequence_length:03d}.pt"
            save_path = os.path.join(save_dir, seq_name)
            torch.save(tensor_seq, save_path)
            print(f"Saved sequence: {save_path}")
