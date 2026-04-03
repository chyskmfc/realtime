from flask import Flask, request, jsonify, send_from_directory, Response
import os
import video_tracker_enhanced as tracker
import time
import numpy as np

app = Flask(__name__, static_folder='.', static_url_path='')

UPLOAD_FOLDER = 'uploads'
OUTPUT_FOLDER = 'Plots/video_results_yolo'

if not os.path.exists(UPLOAD_FOLDER):
    os.makedirs(UPLOAD_FOLDER)
if not os.path.exists(OUTPUT_FOLDER):
    os.makedirs(OUTPUT_FOLDER)

# Serve the main dashboard
@app.route('/')
def index():
    return send_from_directory('.', 'index.html')

@app.route('/<path:path>')
def serve_static(path):
    return send_from_directory('.', path)

@app.route('/upload', methods=['POST'])
def upload_video():
    if 'video' not in request.files:
        return jsonify({"status": "error", "message": "No video file provided"}), 400
    
    file = request.files['video']
    if file.filename == '':
        return jsonify({"status": "error", "message": "Empty filename"}), 400

    filename = os.path.join(UPLOAD_FOLDER, file.filename)
    file.save(filename)

    print(f"📥 Video uploaded: {filename}. Starting Enhanced Tracker...")
    
    output_filename = os.path.join(OUTPUT_FOLDER, 'annotated_' + file.filename)

    # Run tracking
    success, msg = tracker.process_video_tracking(filename, output_filename)

    if success:
        print(f"✅ Tracking calculation finished. Output is {output_filename}")
        return jsonify({
            "status": "success", 
            "message": "Tracking completed!", 
            "video_url": output_filename.replace('\\', '/')
        })
    else:
        print(f"❌ Tracking failed: {msg}")
        return jsonify({"status": "error", "message": msg}), 500

@app.route('/camera', methods=['POST'])
def camera_video():
    print("🎥 Starting Camera capture (reading device 0)...")
    output_filename = os.path.join(OUTPUT_FOLDER, 'camera_output.mp4')
    
    # Run tracking on source '0'
    success, msg = tracker.process_video_tracking(0, output_filename)

    if success:
         return jsonify({
            "status": "success", 
            "message": "Camera capturing stopped/finished!", 
            "video_url": output_filename.replace('\\', '/')
        })
    else:
        return jsonify({"status": "error", "message": msg}), 500

# 新增：实时流生成器
def generate_mjpeg_stream():
    import cv2
    from ultralytics import YOLO
    
    print("🚀 Starting MJPEG Frame Generator for Camera (Multi-Target Person Tracking)...")
    model = YOLO('yolov8n.pt')
    cap = cv2.VideoCapture(0)
    person_class_id = 0
    conf_threshold = 0.45
    
    if not cap.isOpened():
        print("❌ Cannot open camera 0 for MJPEG")
        return

    kf_dict = {}
    trajectory_dict = {}
    missed_frames = {}

    def get_track_color(id):
        colors = [
            (0, 0, 255), (0, 255, 0), (255, 0, 0), 
            (0, 255, 255), (255, 0, 255), (255, 255, 0),
            (255, 128, 0), (0, 128, 255), (0, 255, 128)
        ]
        return colors[id % len(colors)]



    while True:
        ret, frame = cap.read()
        if not ret:
            time.sleep(0.05)
            continue

        results = model.track(
            frame,
            persist=True,
            verbose=False,
            conf=conf_threshold,
            iou=0.45,
            tracker='botsort.yaml'
        )[0]
        active_ids = set()

        if results.boxes is not None and len(results.boxes) > 0:
            for box in results.boxes:
                if box.id is None:
                    continue
                cls = int(box.cls[0])
                conf = float(box.conf[0])
                track_id = int(box.id[0])

                if cls == person_class_id and conf >= conf_threshold: # 0 is person
                    active_ids.add(track_id)
                    x1, y1, x2, y2 = map(int, box.xyxy[0])
                    cx = float((x1 + x2) / 2.0)
                    cy = float((y1 + y2) / 2.0)
                    box_area = max((x2 - x1) * (y2 - y1), 1)
                    adaptive_meas_var = float(np.clip(2500.0 / box_area, 0.8, 3.5))

                    if track_id not in kf_dict:
                        kf_dict[track_id] = tracker.KalmanFilter2D(T=1.0 / 25.0, process_var=0.03, meas_var=2.5)
                        kf_dict[track_id].x[:2] = np.array([[cx], [cy]], dtype=float)
                        trajectory_dict[track_id] = []
                        missed_frames[track_id] = 0

                    missed_frames[track_id] = 0
                    est = kf_dict[track_id].update((cx, cy), adaptive_meas_var=adaptive_meas_var)
                    trajectory_dict[track_id].append((int(est[0]), int(est[1])))
                    if len(trajectory_dict[track_id]) > 60:
                        trajectory_dict[track_id] = trajectory_dict[track_id][-60:]

                    color = get_track_color(track_id)
                    cv2.rectangle(frame, (x1, y1), (x2, y2), color, 2)
                    cv2.putText(frame, f'Person #{track_id} {conf:.2f}', (x1, y1 - 5),
                                cv2.FONT_HERSHEY_SIMPLEX, 0.5, color, 1)
                    cv2.circle(frame, (int(est[0]), int(est[1])), 5, color, -1)

        stale_ids = []
        for track_id, kf in kf_dict.items():
            if track_id in active_ids:
                continue
            missed_frames[track_id] = missed_frames.get(track_id, 0) + 1
            if missed_frames[track_id] <= 8:
                pred = kf.predict()
                trajectory_dict.setdefault(track_id, []).append((int(pred[0]), int(pred[1])))
                if len(trajectory_dict[track_id]) > 60:
                    trajectory_dict[track_id] = trajectory_dict[track_id][-60:]
            else:
                stale_ids.append(track_id)

        for stale_id in stale_ids:
            kf_dict.pop(stale_id, None)
            trajectory_dict.pop(stale_id, None)
            missed_frames.pop(stale_id, None)

        # Draw trajectories
        for t_id, points in trajectory_dict.items():
            if len(points) > 1:
                color = get_track_color(t_id)
                for i in range(1, len(points)):
                    thickness = 2 if i >= len(points) - 10 else 1
                    cv2.line(frame, points[i-1], points[i], color, thickness)

        ret, buffer = cv2.imencode('.jpg', frame)
        if not ret:
            continue
        
        frame_bytes = buffer.tobytes()
        yield (b'--frame\r\n'
               b'Content-Type: image/jpeg\r\n\r\n' + frame_bytes + b'\r\n')

@app.route('/video_feed')
def video_feed():
    return Response(generate_mjpeg_stream(),
                    mimetype='multipart/x-mixed-replace; boundary=frame')

# 新增：代理播放已被保存的 annotated_*.mp4 (解决 mp4v 浏览器不兼容问题)
@app.route('/video_feed_file')
def video_feed_file():
    filepath = request.args.get('path', '')
    if not filepath or not os.path.exists(filepath):
        return "Video not found", 404

    def generate_saved_frames():
        import cv2
        cap = cv2.VideoCapture(filepath)
        while True:
            ret, frame = cap.read()
            if not ret:
                break
            
            ret, buffer = cv2.imencode('.jpg', frame)
            if not ret:
                continue
            
            yield (b'--frame\r\n'
                   b'Content-Type: image/jpeg\r\n\r\n' + buffer.tobytes() + b'\r\n')
            
            # 控制帧率，防止拉取太快 (休眠 1/FPS 秒, 假设 25fps)
            time.sleep(0.04)
        cap.release()

    return Response(generate_saved_frames(),
                    mimetype='multipart/x-mixed-replace; boundary=frame')

if __name__ == '__main__':
    print("🚀 Flask Edge IoT Server launching at http://127.0.0.1:5000")
    app.run(host='127.0.0.1', port=5000, debug=False)
