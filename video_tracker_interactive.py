import cv2
import numpy as np
import matplotlib.pyplot as plt
import os

def run_tracking(video_path, output_dir='Plots/video_results'):
    if not os.path.exists(output_dir):
        os.makedirs(output_dir)

    # ----------------------------------------------------------------
    # 2D KALMAN FILTER CLASS
    # ----------------------------------------------------------------
    class KalmanFilter2D:
        def __init__(self, T=1.0, process_var=0.1, meas_var=2.0):
            self.x = np.zeros((4, 1))
            self.F = np.array([
                [1, 0, T, 0],
                [0, 1, 0, T],
                [0, 0, 1, 0],
                [0, 0, 0, 1]
            ])
            self.H = np.array([
                [1, 0, 0, 0],
                [0, 1, 0, 0]
            ])
            self.Q = process_var * np.eye(4)
            self.R = meas_var * np.eye(2)
            self.P = np.eye(4) * 100.0

        def predict(self):
            self.x = self.F @ self.x
            self.P = self.F @ self.P @ self.F.T + self.Q
            return self.x[:2].flatten()

        def update(self, z):
            z = np.array(z).reshape(2, 1)
            y = z - self.H @ self.x
            S = self.H @ self.P @ self.H.T + self.R
            K = self.P @ self.H.T @ np.linalg.inv(S)
            self.x = self.x + K @ y
            self.P = (np.eye(4) - K @ self.H) @ self.P
            return self.x[:2].flatten()

    # ----------------------------------------------------------------
    # VIDEO PROCESSING
    # ----------------------------------------------------------------
    cap = cv2.VideoCapture(video_path)
    if not cap.isOpened():
        return False, f"Cannot open video {video_path}"

    from ultralytics import YOLO
    print("🚀 Loading YOLOv8 model for interactive tracking...")
    model = YOLO('yolov8n.pt')

    kf = KalmanFilter2D(T=1.0, process_var=0.05, meas_var=1.5)
    kf_initialized = False

    measured_path = []
    estimated_path = []
    frame_count = 0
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

        for box in results.boxes:
            cls = int(box.cls[0])
            conf = float(box.conf[0])
            
            if cls == ELEPHANT_CLASS_ID and conf > 0.4:
                if conf > max_conf:
                    max_conf = conf
                    x1, y1, x2, y2 = map(int, box.xyxy[0])
                    best_box = (x1, y1, x2, y2)
                    cx = int((x1 + x2) / 2)
                    cy = int((y1 + y2) / 2)
                    best_center = (cx, cy)

        if best_center is not None:
            measured_path.append([best_center[0], best_center[1]])
            if not kf_initialized:
                kf.x[:2] = np.array([[best_center[0]], [best_center[1]]])
                kf_initialized = True
            
            # Draw YOLO Bounding Box
            x1, y1, x2, y2 = best_box
            cv2.rectangle(frame, (x1, y1), (x2, y2), (0, 0, 255), 2)
            cv2.putText(frame, f'Elephant {max_conf:.2f}', (x1, y1 - 5), 
                        cv2.FONT_HERSHEY_SIMPLEX, 0.5, (0, 0, 255), 1)
            cv2.circle(frame, best_center, 4, (0, 0, 255), -1)

        if kf_initialized:
            if best_center is not None:
                est = kf.update(best_center)
            else:
                est = kf.predict()
            estimated_path.append([int(est[0]), int(est[1])])
            cv2.circle(frame, (int(est[0]), int(est[1])), 6, (0, 255, 0), 2)

        if frame_count in [30, 60, 90, 120]:
            cv2.imwrite(os.path.join(output_dir, f'frame_{frame_count}.png'), frame)

        if frame_count > 150: # Break early for performance
            break

    cap.release()

    measured_path = np.array(measured_path)
    estimated_path = np.array(estimated_path)

    if len(measured_path) > 0 and len(estimated_path) > 0:
        plt.figure(figsize=(10,6))
        plt.plot(measured_path[:,0], measured_path[:,1], 'r.', label='Measurements')
        plt.plot(estimated_path[:,0], estimated_path[:,1], 'g-', label='Kalman Estimates')
        plt.gca().invert_yaxis()
        plt.xlabel('X (px)')
        plt.ylabel('Y (px)')
        plt.title('Interactive 2D Video Trajectory Tracking')
        plt.legend()
        plt.grid(True, alpha=0.3)
        plt.savefig(os.path.join(output_dir, 'trajectory_comparison.png'), bbox_inches='tight')
        plt.close()
        return True, "Success"
    else:
        return False, "No tracking data generated from the video"
