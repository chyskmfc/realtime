import cv2
import numpy as np
import matplotlib.pyplot as plt
import os
from ultralytics import YOLO

# Create folder for outputs
output_dir = 'Plots/video_results_yolo'
if not os.path.exists(output_dir):
    os.makedirs(output_dir)

# ----------------------------------------------------------------
# 2D KALMAN FILTER CLASS
# ----------------------------------------------------------------
class KalmanFilter2D:
    def __init__(self, T=1.0, process_var=0.1, meas_var=2.0):
        # State: [x, y, vx, vy]^T
        self.x = np.zeros((4, 1))
        # Transition matrix F
        self.F = np.array([
            [1, 0, T, 0],
            [0, 1, 0, T],
            [0, 0, 1, 0],
            [0, 0, 0, 1]
        ])
        # Measurement matrix H (we directly measure x, y)
        self.H = np.array([
            [1, 0, 0, 0],
            [0, 1, 0, 0]
        ])
        # Covariances
        self.Q = process_var * np.eye(4)
        self.R = meas_var * np.eye(2)
        self.P = np.eye(4) * 100.0  # Initial uncertainty

    def predict(self):
        self.x = self.F @ self.x
        self.P = self.F @ self.P @ self.F.T + self.Q
        return self.x[:2].flatten()

    def update(self, z):
        z = np.array(z).reshape(2, 1)
        # Innovation
        y = z - self.H @ self.x           
        S = self.H @ self.P @ self.H.T + self.R
        K = self.P @ self.H.T @ np.linalg.inv(S) # Gain
        self.x = self.x + K @ y
        self.P = (np.eye(4) - K @ self.H) @ self.P
        return self.x[:2].flatten()

# ----------------------------------------------------------------
# VIDEO PROCESSING WITH YOLO
# ----------------------------------------------------------------
print("🚀 Loading YOLOv8 model...")
# Load YOLOv8-Nano (highly efficient)
model = YOLO('yolov8n.pt') 

video_path = 'uploads/2835528-hd_1920_1080_25fps.mp4'
cap = cv2.VideoCapture(video_path)

if not cap.isOpened():
    print(f"❌ Error: Cannot open video {video_path}")
    exit(1)

# Initialize Kalman
kf = KalmanFilter2D(T=1.0, process_var=0.05, meas_var=1.5)
kf_initialized = False

# History values for plotting comparison
measured_path = []
estimated_path = []
frame_count = 0

print("🚀 Starting YOLO + Kalman Video Tracking...")

# Elephant class id in COCO is 20
ELEPHANT_CLASS_ID = 20

while True:
    ret, frame = cap.read()
    if not ret:
        break
    
    frame_count += 1
    
    # 1. YOLO Inference
    results = model(frame)[0]
    
    best_center = None
    best_box = None
    max_conf = 0.0

    # 2. Extract bounding boxes and filter for elephant
    for box in results.boxes:
        cls = int(box.cls[0])
        conf = float(box.conf[0])
        
        if cls == ELEPHANT_CLASS_ID and conf > 0.4:
            if conf > max_conf:
                max_conf = conf
                # Convert to integer coords
                x1, y1, x2, y2 = map(int, box.xyxy[0])
                best_box = (x1, y1, x2, y2)
                cx = int((x1 + x2) / 2)
                cy = int((y1 + y2) / 2)
                best_center = (cx, cy)

    if best_center is not None:
        measured_path.append([best_center[0], best_center[1]])
        
        # 3. Kalman update
        if not kf_initialized:
            kf.x[:2] = np.array([[best_center[0]], [best_center[1]]])
            kf_initialized = True
        
        # Draw YOLO Bounding Box (Red)
        x1, y1, x2, y2 = best_box
        cv2.rectangle(frame, (x1, y1), (x2, y2), (0, 0, 255), 2) 
        cv2.putText(frame, f'Elephant {max_conf:.2f}', (x1, y1 - 5), 
                    cv2.FONT_HERSHEY_SIMPLEX, 0.5, (0, 0, 255), 1)
        cv2.circle(frame, best_center, 4, (0, 0, 255), -1) 
    else:
        # If elephant is not detected/occluded, predict with Kalman
        pass

    if kf_initialized:
        # Kalman Predict & Update
        if best_center is not None:
            est = kf.update(best_center)
        else:
            est = kf.predict() # Only predict if no measurement
        estimated_path.append([int(est[0]), int(est[1])])
        
        # Draw Estimate (Green circle)
        cv2.circle(frame, (int(est[0]), int(est[1])), 6, (0, 255, 0), 2) 
        
    # Save some intermediate frames outputs for display
    if frame_count in [30, 60, 90, 120, 150]:
        cv2.imwrite(f'{output_dir}/frame_{frame_count}.png', frame)
        print(f"✅ Saved output frame update to frame {frame_count}")

    # Break early after some representative frames for speed if needed
    if frame_count > 180:
        break

cap.release()

# ----------------------------------------------------------------
# COMPLICATION PLOTS
# ----------------------------------------------------------------
measured_path = np.array(measured_path)
estimated_path = np.array(estimated_path)

if len(measured_path) > 0 and len(estimated_path) > 0:
    plt.figure(figsize=(10,6))
    plt.plot(measured_path[:,0], measured_path[:,1], 'r.', label='YOLO Detections (cx, cy)')
    plt.plot(estimated_path[:,0], estimated_path[:,1], 'g-', label='Kalman Estimates (Smooth)')
    plt.gca().invert_yaxis() # Invert Y for image-space coordinate
    plt.xlabel('X (px)')
    plt.ylabel('Y (px)')
    plt.title('2D Video Trajectory: YOLO vs Kalman Estimated')
    plt.legend()
    plt.grid(True, alpha=0.3)
    plt.savefig(f'{output_dir}/trajectory_comparison.png', bbox_inches='tight')
    plt.close()
    print("✅ Saved 2D Trajectory comparison plot.")
else:
    print("⚠️ Warning: No frames with detected elephant to generate paths comparison.")

print(f"\n✅ YOLO Video Tracking pipeline finished! Results saved in {output_dir}")
