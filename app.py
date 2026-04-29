from flask import Flask, request, jsonify, send_from_directory, Response
import os
import video_tracker_enhanced as tracker
import time

app = Flask(__name__, static_folder='.', static_url_path='')

UPLOAD_FOLDER = 'uploads'
OUTPUT_FOLDER = 'Plots/video_results_yolo'
TRACKING_CONFIG = tracker.resolve_tracking_config({
    'model_path': 'yolov8n.pt',
    'conf_threshold': 0.35,
    'input_size': 512,
    'detect_every_n_frames': 2,
    'min_box_area': 900.0,
    'max_trace_length': 45,
    'max_lost_frames': 15,
    'min_lock_frames': 2,
    'reacquire_distance_ratio': 0.18,
    'max_innovation': 130.0,
    'max_velocity': 160.0,
    'box_smoothing_alpha': 0.65,
    'alarm_trigger_person_count': 1,
    'show_all_candidates': True,
})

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
    success, result = tracker.process_video_tracking(
        filename,
        output_filename,
        tracking_config=TRACKING_CONFIG,
    )

    if success:
        print(f"✅ Alarm detection finished. Output is {output_filename}")
        return jsonify({
            "status": "success",
            "message": result["message"],
            "video_url": output_filename.replace('\\', '/'),
            "alarm": result["alarm"],
            "alarm_triggered": result["alarm_triggered"],
            "max_person_count": result["max_person_count"],
            "first_alarm_frame": result["first_alarm_frame"],
            "candidate_count": result["candidate_count"],
            "primary_track_id": result["primary_track_id"],
        })
    else:
        error_message = result["message"] if isinstance(result, dict) else result
        print(f"❌ Alarm detection failed: {error_message}")
        return jsonify({"status": "error", "message": error_message}), 500

@app.route('/camera', methods=['POST'])
def camera_video():
    print("🎥 Starting Camera capture (reading device 0)...")
    output_filename = os.path.join(OUTPUT_FOLDER, 'camera_output.mp4')
    
    # Run tracking on source '0'
    success, result = tracker.process_video_tracking(
        0,
        output_filename,
        tracking_config=TRACKING_CONFIG,
    )

    if success:
         return jsonify({
            "status": "success",
            "message": result["message"],
            "video_url": output_filename.replace('\\', '/'),
            "alarm": result["alarm"],
            "alarm_triggered": result["alarm_triggered"],
            "max_person_count": result["max_person_count"],
            "first_alarm_frame": result["first_alarm_frame"],
            "candidate_count": result["candidate_count"],
            "primary_track_id": result["primary_track_id"],
        })
    else:
        error_message = result["message"] if isinstance(result, dict) else result
        return jsonify({"status": "error", "message": error_message}), 500

# 实时流生成器：复用统一多目标检测与报警内核

def generate_mjpeg_stream():
    print("🚀 Starting MJPEG Frame Generator for Camera (Multi-Target Alarm Detection)...")
    yield from tracker.generate_mjpeg_stream(0, tracking_config=TRACKING_CONFIG)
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
