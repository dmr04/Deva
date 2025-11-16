import cv2
import torch
from ultralytics import YOLO
from deep_sort_realtime.deepsort_tracker import DeepSort
from collections import defaultdict, deque, Counter
from model import ActionRecognitionModel
from torchvision import transforms
import numpy as np
import os
import random
from action_templates import action_templates  # Imported from external file

# ==== CONFIG ====
VIDEO_PATH = "input_video.mp4"  # Change this to your input video
YOLO_MODEL = "yolov8x.pt"
SEQ_LEN = 10
ACTION_THRESH = 0.5  # Confidence threshold to display action
OUTPUT_PATH = "annotated_output.mp4"
SUMMARY_PATH = "summary.txt"

# ==== Load YOLOv8 ====
yolo = YOLO(YOLO_MODEL)

# ==== Load DeepSORT ====
deep_sort = DeepSort(
    max_age=60,
    n_init=2,
    max_cosine_distance=0.3,
    nn_budget=100
)
  

# ==== Load Action Model ====
checkpoint = torch.load("trained_model.pth", map_location=torch.device('cpu'))
label_map = {v: k for k, v in checkpoint['label_map'].items()}
action_model = ActionRecognitionModel(num_classes=len(label_map))
action_model.load_state_dict(checkpoint['model_state_dict'])
action_model.eval()
device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
action_model.to(device)

# ==== Frame Buffers per Track ID ====
buffers = defaultdict(lambda: deque(maxlen=SEQ_LEN))
actions = dict()  # {id: (label, confidence)}
action_history = defaultdict(list)  # {id: [label1, label2, ...]}

# ==== Dynamic sentence templates ====
sentence_templates = [
    "It looks like person {id} is {action}.",
    "Person {id} appears to be {action}.",
    "From the video, person {id} is likely {action}.",
    "We can see person {id} is {action}.",
    "Person {id} is currently {action}."
]

# ==== Preprocessing ====
transform = transforms.Compose([
    transforms.ToPILImage(),
    transforms.Resize((224, 224)),
    transforms.ToTensor()
])

# ==== Video Read/Write ====
cap = cv2.VideoCapture(VIDEO_PATH)
fps = cap.get(cv2.CAP_PROP_FPS)
width = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
height = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
fourcc = cv2.VideoWriter_fourcc(*'mp4v')
out = cv2.VideoWriter(OUTPUT_PATH, fourcc, fps, (width, height))

while True:
    ret, frame = cap.read()
    if not ret:
        break

    detections = yolo(frame)[0]
    dets = []

    for box in detections.boxes:
        cls = int(box.cls[0])
        if int(cls) == 0:  # Person only
            xyxy = box.xyxy[0].cpu().numpy()
            conf = float(box.conf[0])
            dets.append(([xyxy[0], xyxy[1], xyxy[2] - xyxy[0], xyxy[3] - xyxy[1]], conf, 'person'))

    tracks = deep_sort.update_tracks(dets, frame=frame)

    for track in tracks:
        if not track.is_confirmed():
            continue
        track_id = track.track_id
        l, t, w, h = track.to_ltrb()
        l, t, r, b = int(l), int(t), int(l + w), int(t + h)

        obj_crop = frame[t:b, l:r]
        if obj_crop.size == 0:
            continue

        # Add frame to buffer
        try:
            tensor = transform(cv2.cvtColor(obj_crop, cv2.COLOR_BGR2RGB))
            buffers[track_id].append(tensor)
        except:
            continue

        # Action prediction if enough frames
        if len(buffers[track_id]) == SEQ_LEN:
            seq = torch.stack(list(buffers[track_id])).unsqueeze(0).to(device)
            with torch.no_grad():
                output = action_model(seq)
                probs = torch.nn.functional.softmax(output, dim=1)
                conf, pred = torch.max(probs, dim=1)
                label = label_map[pred.item()]
                actions[track_id] = (label, conf.item())
                action_history[track_id].append(label)

        # Draw box and label
        action_text = f"ID {track_id}"
        if track_id in actions and actions[track_id][1] > ACTION_THRESH:
            label, conf = actions[track_id]
            action_text += f" | {label} ({conf*100:.1f}%)"

        color = (0, 255, 0)
        cv2.rectangle(frame, (l, t), (r, b), color, 2)
        cv2.putText(frame, action_text, (l, t - 10), cv2.FONT_HERSHEY_SIMPLEX, 0.6, color, 2)

    out.write(frame)
    cv2.imshow("Annotated", frame)
    if cv2.waitKey(1) & 0xFF == ord('q'):
        break

cap.release()
out.release()
cv2.destroyAllWindows()

print(f"✅ Saved annotated video to {OUTPUT_PATH}")

# ==== Generate Summary ====
summary_lines = []
print("\n📋 Summary of Video:")
for tid, acts in action_history.items():
    if acts:
        most_common = Counter(acts).most_common(1)[0][0]
        phrase = action_templates.get(most_common, most_common.lower())
        sentence_template = random.choice(sentence_templates)
        sentence = sentence_template.format(id=tid, action=phrase)
        print("-", sentence)
        summary_lines.append(sentence)

# Save to file
with open(SUMMARY_PATH, "w") as f:
    f.write("\n".join(summary_lines))
print(f"📝 Summary saved to {SUMMARY_PATH}")
