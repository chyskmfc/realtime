import cv2
from ultralytics import YOLO

model = YOLO('yolov8n.pt')
video_path = 'sample_video.mp4'
cap = cv2.VideoCapture(video_path)

for i in range(10):  # Test first 10 frames
    ret, frame = cap.read()
    if not ret:
        break
    
    results = model(frame)[0]
    print(f"\n--- Frame {i} ---")
    for box in results.boxes:
        cls = int(box.cls[0])
        name = model.names[cls]
        conf = float(box.conf[0])
        print(f"Detected: {name} (ID: {cls}) Conf: {conf:.2f}")

cap.release()
print("\nDebug finished!")
