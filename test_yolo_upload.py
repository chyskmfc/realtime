import cv2
from ultralytics import YOLO

print("🚀 Loading YOLOv8n MODEL...")
model = YOLO('yolov8n.pt')
# Test weight on candidate video in uploads/
video_path = 'uploads/2835528-hd_1920_1080_25fps.mp4'
# check if file exists
import os
if not os.path.exists(video_path):
    print(f"❌ Error: {video_path} does not exist!")
    exit(1)

cap = cv2.VideoCapture(video_path)
cap.set(cv2.CAP_PROP_POS_FRAMES, 50)  # Test frame 50

ret, frame = cap.read()
if ret:
    results = model(frame)[0]
    print("\n--- Frame 50 ---")
    detections_found = False
    for box in results.boxes:
        cls = int(box.cls[0])
        name = model.names[cls]
        conf = float(box.conf[0])
        print(f"Detected: {name} (ID: {cls}) Conf: {conf:.2f}")
        detections_found = True
    if not detections_found:
        print("No detections found.")
    
    # Save frame for visual check
    cv2.imwrite('Plots/test_upload_frame_50.png', frame)
    print("✅ Saved output frame to Plots/test_upload_frame_50.png")

cap.release()
print("\nDebug with uploaded video finished!")
