import cv2
import numpy as np
import os
from ultralytics import YOLO

# ----------------------------------------------------------------
# 2D KALMAN FILTER CLASS
# ----------------------------------------------------------------
class KalmanFilter2D:
    def __init__(self, T=1.0, process_var=0.03, meas_var=4.0):
        # State: [x, y, vx, vy]^T
        self.x = np.zeros((4, 1), dtype=float)
        # Transition matrix F
        self.F = np.array([
            [1, 0, T, 0],
            [0, 1, 0, T],
            [0, 0, 1, 0],
            [0, 0, 0, 1]
        ], dtype=float)
        # Measurement matrix H
        self.H = np.array([
            [1, 0, 0, 0],
            [0, 1, 0, 0]
        ], dtype=float)
        # Covariances
        self.base_Q = process_var * np.eye(4, dtype=float)
        self.R = meas_var * np.eye(2, dtype=float)
        self.P = np.eye(4, dtype=float) * 25.0
        self.last_prediction = self.x[:2].flatten()

    def set_dt(self, T):
        self.F = np.array([
            [1, 0, T, 0],
            [0, 1, 0, T],
            [0, 0, 1, 0],
            [0, 0, 0, 1]
        ], dtype=float)

    def predict(self):
        self.x = self.F @ self.x
        self.P = self.F @ self.P @ self.F.T + self.base_Q
        self.last_prediction = self.x[:2].flatten()
        return self.last_prediction

    def update(self, z, adaptive_meas_var=None):
        if z is None:
            return self.predict()

        prediction = self.predict()
        z = np.array(z, dtype=float).reshape(2, 1)
        residual = z.flatten() - prediction
        innovation_norm = float(np.linalg.norm(residual))

        adaptive_scale = 1.0
        if adaptive_meas_var is not None:
            adaptive_scale = max(0.6, adaptive_meas_var)
        elif innovation_norm > 0:
            adaptive_scale = min(4.0, max(0.8, innovation_norm / 25.0))

        adaptive_R = self.R * adaptive_scale
        y = z - self.H @ self.x
        S = self.H @ self.P @ self.H.T + adaptive_R
        K = self.P @ self.H.T @ np.linalg.inv(S)
        self.x = self.x + K @ y
        self.P = (np.eye(4) - K @ self.H) @ self.P
        return self.x[:2].flatten()

# ----------------------------------------------------------------
# CORE PROCESSING FUNCTION
# ----------------------------------------------------------------
def process_video_tracking(source, output_video_path, model_path='yolov8n.pt', target_class_id=0, target_label='Person', conf_threshold=0.45, max_trace_length=60):
    """
    Processes a video source (filepath or camera index) with YOLOv8 & Kalman Filter.
    Saves the full annotated video to output_video_path drawing bounding boxes AND the historical trajectory.
    target_class_id defaults to COCO person class (0).
    """
    print(f"🚀 Loading YOLOv8 model from {model_path}...")
    model = YOLO(model_path)

    # Open Video Capture
    # If source is digit string like "0", convert to int for webcam
    if isinstance(source, str) and source.isdigit():
        source = int(source)
    
    cap = cv2.VideoCapture(source)
    if not cap.isOpened():
        return False, f"Cannot open video source: {source}"

    width  = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
    height = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
    fps    = cap.get(cv2.CAP_PROP_FPS)
    if fps <= 0:
        fps = 25.0
    dt = 1.0 / fps

    fourcc = cv2.VideoWriter_fourcc(*'mp4v')
    out = cv2.VideoWriter(output_video_path, fourcc, fps, (width, height))

    # 多目标追踪字典
    # 对接 { track_id: KalmanFilter2D() }
    kf_dict = {}
    # 对接 { track_id: [(x, y), ...] }
    trajectory_dict = {}

    missed_frames = {}

    def get_track_color(id):
        colors = [
            (0, 0, 255), (0, 255, 0), (255, 0, 0), 
            (0, 255, 255), (255, 0, 255), (255, 255, 0),
            (255, 128, 0), (0, 128, 255), (0, 255, 128)
        ]
        return colors[id % len(colors)]

    frame_count = 0

    print(f"🎬 Multi-Target Processing started: {source} -> Output: {output_video_path}")

    while True:
        ret, frame = cap.read()
        if not ret:
            break
        
        frame_count += 1
        
        # 1. YOLO Track (persist=True 开启连续 ID 追踪)
        results = model.track(
            frame,
            persist=True,
            verbose=False,
            conf=conf_threshold,
            iou=0.45,
            tracker='botsort.yaml'
        )[0]

        active_ids = set()

        # 2. 遍历所有检测到的物体
        if results.boxes is not None and len(results.boxes) > 0:
            for box in results.boxes:
                cls = int(box.cls[0])
                conf = float(box.conf[0])

                if cls == target_class_id and conf >= conf_threshold:
                    if box.id is None:
                        continue

                    track_id = int(box.id[0])
                    active_ids.add(track_id)

                    x1, y1, x2, y2 = map(int, box.xyxy[0])
                    cx = float((x1 + x2) / 2.0)
                    cy = float((y1 + y2) / 2.0)
                    box_area = max((x2 - x1) * (y2 - y1), 1)
                    adaptive_meas_var = float(np.clip(2500.0 / box_area, 0.8, 3.5))

                    if track_id not in kf_dict:
                        kf_dict[track_id] = KalmanFilter2D(T=dt, process_var=0.03, meas_var=2.5)
                        kf_dict[track_id].x[:2] = np.array([[cx], [cy]], dtype=float)
                        trajectory_dict[track_id] = []
                        missed_frames[track_id] = 0
                    else:
                        kf_dict[track_id].set_dt(dt)

                    missed_frames[track_id] = 0
                    est = kf_dict[track_id].update((cx, cy), adaptive_meas_var=adaptive_meas_var)
                    trajectory_dict[track_id].append((int(est[0]), int(est[1])))
                    if len(trajectory_dict[track_id]) > max_trace_length:
                        trajectory_dict[track_id] = trajectory_dict[track_id][-max_trace_length:]

                    color = get_track_color(track_id)
                    cv2.rectangle(frame, (x1, y1), (x2, y2), color, 2)
                    cv2.putText(frame, f'{target_label} #{track_id} {conf:.2f}', (x1, y1 - 5),
                                cv2.FONT_HERSHEY_SIMPLEX, 0.5, color, 1)
                    cv2.circle(frame, (int(cx), int(cy)), 4, color, -1)
                    cv2.circle(frame, (int(est[0]), int(est[1])), 5, color, -1)

        stale_ids = []
        for track_id, kf in kf_dict.items():
            if track_id in active_ids:
                continue

            missed_frames[track_id] = missed_frames.get(track_id, 0) + 1
            if missed_frames[track_id] <= 8:
                pred = kf.predict()
                trajectory_dict.setdefault(track_id, []).append((int(pred[0]), int(pred[1])))
                if len(trajectory_dict[track_id]) > max_trace_length:
                    trajectory_dict[track_id] = trajectory_dict[track_id][-max_trace_length:]
            else:
                stale_ids.append(track_id)

        for stale_id in stale_ids:
            kf_dict.pop(stale_id, None)
            trajectory_dict.pop(stale_id, None)
            missed_frames.pop(stale_id, None)

        # 4. 绘制所有存活的轨迹
        for t_id, points in trajectory_dict.items():
            if len(points) > 1:
                color = get_track_color(t_id)
                for i in range(1, len(points)):
                    thickness = 2 if i >= len(points) - 10 else 1
                    cv2.line(frame, points[i-1], points[i], color, thickness)

        # Write frame
        out.write(frame)

        if frame_count % 50 == 0:
            print(f"Processed {frame_count} frames multi-obj...")

    cap.release()
    out.release()
    print(f"✅ Multi-target Processing completed. Total frames: {frame_count}")
    return True, "Success"

if __name__ == "__main__":
    # Test quickly if run standalone
    test_video = 'sample_video.mp4'
    output_video = 'Plots/video_results_yolo/output_test.mp4'
    if not os.path.exists('Plots/video_results_yolo'):
        os.makedirs('Plots/video_results_yolo')
    
    if os.path.exists(test_video):
         process_video_tracking(test_video, output_video)
    else:
         print(f"Test video {test_video} not found, skip test run.")
