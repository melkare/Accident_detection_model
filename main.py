import torch
import cv2
import numpy as np
from datetime import datetime

# Load YOLOv5s model
model = torch.hub.load('ultralytics/yolov5', 'yolov5s', trust_repo=True)

# Classes of interest
vehicle_classes = ['car', 'truck', 'bus', 'motorbike']
person_class = 'person'

# Video path - UPDATE THIS TO YOUR VIDEO PATH
video_path = r"C:\Users\Lenovo\Downloads\car vs bike accident cctv video in pollachi.mp4"
cap = cv2.VideoCapture(video_path)
fps = cap.get(cv2.CAP_PROP_FPS) or 30  # fallback to 30 if FPS can't be read


# Logging variables
accident_happened = False
accident_count = 0
accident_frames = []

# IoU threshold to count as accident
iou_threshold = 0.3
frame_num = 0

# === Helper Functions ===

def get_center(box):
    x, y, w, h = box
    return np.array([x + w / 2, y + h / 2])

def compute_iou(boxA, boxB):
    xA = max(boxA[0], boxB[0])
    yA = max(boxA[1], boxB[1])
    xB = min(boxA[0] + boxA[2], boxB[0] + boxB[2])
    yB = min(boxA[1] + boxA[3], boxB[1] + boxB[3])

    interArea = max(0, xB - xA) * max(0, yB - yA)
    if interArea == 0:
        return 0.0

    boxAArea = boxA[2] * boxA[3]
    boxBArea = boxB[2] * boxB[3]
    iou = interArea / float(boxAArea + boxBArea - interArea)
    return iou

# === Main Loop ===

if not cap.isOpened():
    print("❌ Error: Could not open video.")
    exit()

while cap.isOpened():
    ret, frame = cap.read()
    if not ret:
        break

    frame_num += 1
    results = model(frame)
    detections = results.xywh[0].cpu().numpy()
    class_names = model.names

    vehicles = []
    people = []

    for *box, conf, cls in detections:
        cls_name = class_names[int(cls)]
        if cls_name in vehicle_classes:
            vehicles.append((cls_name, box))
        elif cls_name == person_class:
            people.append((cls_name, box))

    # Draw detections
    for cls_name, box in vehicles:
        x, y, w, h = map(int, box)
        cv2.rectangle(frame, (x, y), (x + w, y + h), (0, 255, 0), 2)
        cv2.putText(frame, cls_name, (x, y - 10), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 255, 0), 2)
    for cls_name, box in people:
        x, y, w, h = map(int, box)
        cv2.rectangle(frame, (x, y), (x + w, y + h), (0, 140, 255), 2)
        cv2.putText(frame, cls_name, (x, y - 10), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 140, 255), 2)

    # Vehicle-vehicle accident detection
    for i in range(len(vehicles)):
        name1, box1 = vehicles[i]
        for j in range(i + 1, len(vehicles)):
            name2, box2 = vehicles[j]
            iou = compute_iou(box1, box2)
            if iou > iou_threshold:
                accident_happened = True
                accident_count += 1
                accident_frames.append(frame_num)

                c1 = get_center(box1)
                c2 = get_center(box2)

                cv2.line(frame, tuple(c1.astype(int)), tuple(c2.astype(int)), (0, 0, 255), 3)
                cv2.putText(frame, 'Accident!', (int((c1[0] + c2[0]) / 2), int((c1[1] + c2[1]) / 2)),
                            cv2.FONT_HERSHEY_SIMPLEX, 1, (0, 0, 255), 3)
                print(f"[ALERT] Vehicle collision: {name1} vs {name2} at frame {frame_num} (IoU={iou:.2f})")

    # Person-vehicle accident detection
    for pname, pbox in people:
        for vname, vbox in vehicles:
            iou = compute_iou(pbox, vbox)
            if iou > iou_threshold:
                accident_happened = True
                accident_count += 1
                accident_frames.append(frame_num)

                pc = get_center(pbox)
                vc = get_center(vbox)

                cv2.line(frame, tuple(pc.astype(int)), tuple(vc.astype(int)), (0, 165, 255), 3)
                cv2.putText(frame, 'Accident!', (int((pc[0] + vc[0]) / 2), int((pc[1] + vc[1]) / 2)),
                            cv2.FONT_HERSHEY_SIMPLEX, 1, (0, 165, 255), 3)
                print(f"[ALERT] Person-vehicle contact: {pname} & {vname} at frame {frame_num} (IoU={iou:.2f})")

    # Display frame
    cv2.imshow("Accident Detection", frame)
    if cv2.waitKey(1) & 0xFF == ord('q'):
        print("🔴 Stopped by user.")
        break

cap.release()
cv2.destroyAllWindows()

# === Write Log File ===

log_file = "accident_log.txt"
with open(log_file, "w", encoding="utf-8") as f:
    f.write("=== Accident Detection Log ===\n")
    f.write(f"Video File: {video_path}\n")
    f.write(f"Processed on: {datetime.now()}\n")
    f.write(f"Video FPS: {fps:.2f}\n\n")

    if accident_happened:
        timestamps = [round(f / fps, 2) for f in sorted(set(accident_frames))]
        f.write(f"🚨 Accidents detected: {accident_count}\n")
        f.write("Timestamps (in seconds):\n")
        for t in timestamps:
            f.write(f"  - {t} seconds\n")
    else:
        f.write("✅ No accidents detected in this video.\n")


print(f"\n✅ Video processed. Log saved to '{log_file}'")

