import torch
import cv2
import os
from torchvision import transforms
from model import ActionRecognitionModel

# 🔁 Convert video to tensor sequence
def video_to_tensor(video_path, seq_len=10, frame_skip=1):
    cap = cv2.VideoCapture(video_path)
    frames = []
    count = 0
    transform = transforms.Compose([
        transforms.ToPILImage(),
        transforms.Resize((224, 224)),
        transforms.ToTensor()
    ])

    while True:
        ret, frame = cap.read()
        if not ret:
            break
        if count % frame_skip == 0:
            frame = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
            tensor = transform(frame)
            frames.append(tensor)
        count += 1
    cap.release()

    if len(frames) == 0:
        return torch.empty(0)
    
    if len(frames) < seq_len:
        frames += [frames[-1]] * (seq_len - len(frames))  # pad

    frames = frames[:seq_len]
    return torch.stack(frames)  # (T, C, H, W)

# 🧠 Predict top-3 actions
def predict_action(video_path, model, idx_to_label, frame_skip=1):
    print(f"🎥 Predicting action for video: {video_path}")
    frames = video_to_tensor(video_path, frame_skip)
    if frames.shape[0] == 0:
        return "❌ No frames extracted!"
    
    with torch.no_grad():
        model.eval()
        output = model(frames.unsqueeze(0).to(device))  # Add batch dimension
        probs = torch.nn.functional.softmax(output, dim=1)
        top_probs, top_idxs = torch.topk(probs, k=3)

    top_preds = [(idx_to_label[idx.item()], round(prob.item() * 100, 2)) for idx, prob in zip(top_idxs[0], top_probs[0])]
    return top_preds

# === Load trained model and label map ===
checkpoint_path = "trained_model.pth"
checkpoint = torch.load(checkpoint_path, map_location=torch.device('cpu'))

device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
model = ActionRecognitionModel(num_classes=len(checkpoint['label_map']))
model.load_state_dict(checkpoint['model_state_dict'])
model = model.to(device)

idx_to_label = {v: k for k, v in checkpoint['label_map'].items()}

# === Run Prediction ===
video_path = r"C:\Users\HP\Downloads\uploaded_video6.mp4"  # 🔁 Replace this with your video file path
results = predict_action(video_path, model, idx_to_label)
print("✅ Top-3 Predicted Actions:")
for label, prob in results:
    print(f"🔹 {label}: {prob}%")
