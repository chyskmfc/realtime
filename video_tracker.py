import cv2
import numpy as np
import matplotlib.pyplot as plt
import os

# Create folder for outputs
if not os.path.exists('Plots/video_results'):
    os.makedirs('Plots/video_results')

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
        y = z - self.H @ self.x           # Innovation
        S = self.H @ self.P @ self.H.T + self.R
        K = self.P @ self.H.T @ np.linalg.inv(S) # Gain
        self.x = self.x + K @ y
        self.P = (np.eye(4) - K @ self.H) @ self.P
        return self.x[:2].flatten()

# ----------------------------------------------------------------
# VIDEO PROCESSING
# ----------------------------------------------------------------
video_path = 'sample_video.mp4'
cap = cv2.VideoCapture(video_path)

if not cap.isOpened():
    print(f"❌ Error: Cannot open video {video_path}")
    exit(1)

# Background Subtractor MOG2
fgbg = cv2.createBackgroundSubtractorMOG2(history=500, varThreshold=50, detectShadows=True)

# Initialize Kalman
kf = KalmanFilter2D(T=1.0, process_var=0.05, meas_var=1.5)
kf_initialized = False

# History values for plotting comparison
measured_path = []
estimated_path = []
frame_count = 0

print("🚀 Starting OpenCV + Kalman Video Tracking...")

while True:
    ret, frame = cap.read()
    if not ret:
        break
    
    frame_count += 1
    
    # 1. Background Subtraction
    fgmask = fgbg.apply(frame)
    
    # Thresholding to remove shadows (shadows are usually 127 in MOG2)
    _, thresh = cv2.threshold(fgmask, 200, 255, cv2.THRESH_BINARY)
    
    # Dilate to merge blobs
    kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (5, 5))
    thresh = cv2.dilate(thresh, kernel, iterations=2)

    # 2. Contour detection
    contours, _ = cv2.findContours(thresh, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    
    max_area = 0
    best_cnt = None
    best_center = None

    for cnt in contours:
        area = cv2.contourArea(cnt)
        if area > 300: # Filter small noise
            if area > max_area:
                max_area = area
                best_cnt = cnt

    if best_cnt is not None:
        (x, y, w, h) = cv2.boundingRect(best_cnt)
        cx = int(x + w / 2)
        cy = int(y + h / 2)
        best_center = (cx, cy)
        measured_path.append([cx, cy])
        
        # 3. Kalman update
        if not kf_initialized:
            kf.x[:2] = np.array([[cx], [cy]])
            kf_initialized = True
        
        # Draw measurement Bounding Box
        cv2.rectangle(frame, (x, y), (x + w, y + h), (0, 0, 255), 2) # Red bounding box
        cv2.circle(frame, (cx, cy), 4, (0, 0, 255), -1) # Red center dot
    else:
        # If object is lost/occluded, predict with Kalman
        pass

    if kf_initialized:
        # Kalman Predict & Update
        if best_center is not None:
            est = kf.update(best_center)
        else:
            est = kf.predict() # Only predict if no measurement
        estimated_path.append([int(est[0]), int(est[1])])
        
        # Draw Estimate
        cv2.circle(frame, (int(est[0]), int(est[1])), 6, (0, 255, 0), 2) # Green circle for estimate
        
    # Save some intermediate frames outputs for display
    if frame_count in [30, 60, 90, 120]:
        cv2.imwrite(f'Plots/video_results/frame_{frame_count}.png', frame)
        print(f"✅ Saved output frame update to frame {frame_count}")

    # Break early after some representative frames for speed if needed
    if frame_count > 150:
        break

cap.release()

# ----------------------------------------------------------------
# COMPLICATION PLOTS
# ----------------------------------------------------------------
measured_path = np.array(measured_path)
estimated_path = np.array(estimated_path)

if len(measured_path) > 0 and len(estimated_path) > 0:
    plt.figure(figsize=(10,6))
    plt.plot(measured_path[:,0], measured_path[:,1], 'r.', label='Measurements (Detected cx, cy)')
    plt.plot(estimated_path[:,0], estimated_path[:,1], 'g-', label='Kalman Estimates (Smooth)')
    plt.gca().invert_yaxis() # Invert Y for image-space coordinate
    plt.xlabel('X (px)')
    plt.ylabel('Y (px)')
    plt.title('2D Video Trajectory: Measured vs Kalman Estimated')
    plt.legend()
    plt.grid(True, alpha=0.3)
    plt.savefig('Plots/video_results/trajectory_comparison.png', bbox_inches='tight')
    plt.close()
    print("✅ Saved 2D Trajectory comparison plot.")
else:
    print("⚠️ Warning: No frames with detected object to generate paths comparison.")

print("\n✅ Video Tracking pipeline finished!")
