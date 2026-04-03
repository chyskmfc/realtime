import cv2
from ultralytics import YOLO

print("🚀 Loading YOLOv8m (Medium) Model...")
model = YOLO('yolov8m.pt')
video_path = 'sample_video.mp4'
cap = cv2.VideoCapture(video_path)

# Skip to frame 30 to test where elephants are definitely visible
cap.set(cv2.CAP_PROP_POS_FRAMES, 30)

for i in range(5):  
    ret, frame = cap.read()
    if not ret:
        break
    
    results = model(frame)[0]
    print(f"\n--- Frame {30+i} ---")
    for box in results.boxes:
        cls = int(box.cls[0])
        name = model.names[cls]
        conf = float(box.conf[0])
        print(f"Detected: {name} (ID: {cls}) Conf: {conf:.2f}")

cap.release()
print("\nDebug with Medium model finished!")
