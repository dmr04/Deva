import cv2
import os

def extract_frames(video_path, output_folder, skip=5):
    os.makedirs(output_folder, exist_ok=True)
    cap = cv2.VideoCapture(video_path)
    count = 0
    frame_id = 0

    while True:
        ret, frame = cap.read()
        if not ret:
            break
        if count % skip == 0:
            filename = os.path.join(output_folder, f"frame_{frame_id:04d}.jpg")
            cv2.imwrite(filename, frame)
            frame_id += 1
        count += 1

    cap.release()

# Example usage
extract_frames("dataset/UCF-101/ApplyEyeMakeup/v_ApplyEyeMakeup_g01_c01.avi", "frames/ApplyEyeMakeup/")
