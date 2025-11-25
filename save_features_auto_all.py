import cv2
import csv
from ultralytics import YOLO
import os

model = YOLO("yolov8s.pt")

VIDEO_DIR = "train_videos"
CONF_THRESH = 0.7
SUBSAMPLE = 3  # keeps every 3rd frame to avoid repetition

ASPECT_RATIO_FALL = 0.75
ORIENTATION_RATIO_THRESHOLD = 1.2

def is_fall(ar, orr, dy, dh):
    score = 0
    if ar <= ASPECT_RATIO_FALL: score += 2
    if orr >= ORIENTATION_RATIO_THRESHOLD: score += 2
    if dy is not None and dy > 5: score += 1
    if dh is not None and dh > 7: score += 1
    return score >= 3

def extract_auto(video_path, writer):
    cap = cv2.VideoCapture(video_path)
    prev_h = None
    prev_cy = None
    fall_started = False
    frame_id = 0

    print("Processing:", video_path)

    while True:
        ret, frame = cap.read()
        if not ret:
            break

        frame_id += 1
        if frame_id % SUBSAMPLE != 0:
            continue

        results = model(frame)
        for info in results:
            for box in info.boxes:
                cls = int(box.cls[0])
                conf = float(box.conf[0])
                if cls != 0 or conf < CONF_THRESH:
                    continue

                x1, y1, x2, y2 = map(int, box.xyxy[0])
                w, h = (x2 - x1), (y2 - y1)
                if w <= 0 or h <= 0:
                    continue

                ar = h / w
                orr = w / h
                area = w * h
                cy = (y1 + y2) // 2

                dy = None if prev_cy is None else cy - prev_cy
                dh = None if prev_h is None else prev_h - h

                prev_cy = cy
                prev_h = h

                # Auto labeling
                if not fall_started:
                    fall_started = is_fall(ar, orr, dy, dh)
                    label = 0
                else:
                    label = 1

                writer.writerow([ar, orr, 0 if dy is None else dy, 0 if dh is None else dh, area, label])

    cap.release()


# MAIN
videos = [f for f in os.listdir(VIDEO_DIR) if f.lower().endswith((".mp4", ".mov", ".avi"))]

with open("fall_dataset.csv", "w", newline="") as f:
    writer = csv.writer(f)
    writer.writerow(["ar","orr","dy","dh","area","label"])

    for v in videos:
        extract_auto(os.path.join(VIDEO_DIR, v), writer)

print("✅ Dataset saved as fall_dataset.csv")
