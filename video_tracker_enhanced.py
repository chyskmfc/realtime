import cv2
import numpy as np
import os
from ultralytics import YOLO


DEFAULT_TRACKING_CONFIG = {
    'model_path': 'yolov8n.pt',
    'target_class_id': 0,
    'target_label': 'Person',
    'conf_threshold': 0.35,
    'iou_threshold': 0.45,
    'input_size': 640,
    'detect_every_n_frames': 2,
    'min_box_area': 900.0,
    'max_trace_length': 45,
    'max_lost_frames': 15,
    'min_lock_frames': 2,
    'reacquire_distance_ratio': 0.18,
    'candidate_match_distance_ratio': 0.12,
    'candidate_max_age': 24,
    'candidate_max_tracks': 8,
    'max_innovation': 140.0,
    'max_velocity': 180.0,
    'process_var': 0.05,
    'meas_var': 2.5,
    'box_smoothing_alpha': 0.65,
    'fps_fallback': 25.0,
    'primary_center_weight': 0.72,
    'primary_area_weight': 0.28,
    'show_all_candidates': True,
    'alarm_trigger_person_count': 1,
}


def resolve_tracking_config(tracking_config=None):
    config = DEFAULT_TRACKING_CONFIG.copy()
    if tracking_config:
        config.update(tracking_config)

    config['detect_every_n_frames'] = max(1, int(config['detect_every_n_frames']))
    config['max_trace_length'] = max(5, int(config['max_trace_length']))
    config['max_lost_frames'] = max(1, int(config['max_lost_frames']))
    config['min_lock_frames'] = max(1, int(config['min_lock_frames']))
    config['input_size'] = max(320, int(config['input_size']))
    config['fps_fallback'] = max(1.0, float(config['fps_fallback']))
    config['min_box_area'] = max(1.0, float(config['min_box_area']))
    config['max_innovation'] = max(10.0, float(config['max_innovation']))
    config['max_velocity'] = max(20.0, float(config['max_velocity']))
    config['candidate_match_distance_ratio'] = max(0.02, float(config['candidate_match_distance_ratio']))
    config['candidate_max_age'] = max(int(config['max_lost_frames']), int(config['candidate_max_age']))
    config['candidate_max_tracks'] = max(1, int(config['candidate_max_tracks']))
    config['primary_center_weight'] = max(0.0, float(config['primary_center_weight']))
    config['primary_area_weight'] = max(0.0, float(config['primary_area_weight']))
    config['show_all_candidates'] = bool(config['show_all_candidates'])
    config['alarm_trigger_person_count'] = max(1, int(config['alarm_trigger_person_count']))
    return config


class KalmanFilter2D:
    def __init__(self, T=1.0, process_var=0.03, meas_var=4.0, max_velocity=180.0):
        self.dt = max(float(T), 1e-3)
        self.max_velocity = float(max_velocity) if max_velocity is not None else None
        self.x = np.zeros((4, 1), dtype=float)
        self.H = np.array([
            [1, 0, 0, 0],
            [0, 1, 0, 0]
        ], dtype=float)
        self.base_Q = float(process_var) * np.eye(4, dtype=float)
        self.R = float(meas_var) * np.eye(2, dtype=float)
        self.P = np.eye(4, dtype=float) * 25.0
        self.last_prediction = self.x[:2].flatten()
        self.set_dt(self.dt)

    def set_dt(self, T):
        self.dt = max(float(T), 1e-3)
        self.F = np.array([
            [1, 0, self.dt, 0],
            [0, 1, 0, self.dt],
            [0, 0, 1, 0],
            [0, 0, 0, 1]
        ], dtype=float)

    def _limit_velocity(self):
        if self.max_velocity is None:
            return

        velocity = self.x[2:4, 0]
        speed = float(np.linalg.norm(velocity))
        if speed > self.max_velocity and speed > 1e-6:
            self.x[2:4, 0] = velocity * (self.max_velocity / speed)

    def predict(self):
        self.x = self.F @ self.x
        self.P = self.F @ self.P @ self.F.T + self.base_Q
        self._limit_velocity()
        self.last_prediction = self.x[:2].flatten()
        return self.last_prediction

    def correct(self, z, adaptive_meas_var=None, max_innovation=None):
        if z is None:
            return self.x[:2].flatten(), False

        z = np.array(z, dtype=float).reshape(2, 1)
        innovation = z - self.H @ self.x
        innovation_norm = float(np.linalg.norm(innovation))

        if max_innovation is not None and innovation_norm > float(max_innovation):
            return self.x[:2].flatten(), False

        adaptive_scale = 1.0
        if adaptive_meas_var is not None:
            adaptive_scale = max(0.6, float(adaptive_meas_var))
        elif innovation_norm > 0:
            adaptive_scale = min(4.0, max(0.8, innovation_norm / 25.0))

        adaptive_R = self.R * adaptive_scale
        S = self.H @ self.P @ self.H.T + adaptive_R
        K = self.P @ self.H.T @ np.linalg.inv(S)
        self.x = self.x + K @ innovation
        self.P = (np.eye(4) - K @ self.H) @ self.P
        self._limit_velocity()
        self.last_prediction = self.x[:2].flatten()
        return self.last_prediction, True

    def update(self, z, adaptive_meas_var=None, max_innovation=None):
        self.predict()
        return self.correct(z, adaptive_meas_var=adaptive_meas_var, max_innovation=max_innovation)


def _normalize_source(source):
    if isinstance(source, str) and source.isdigit():
        return int(source)
    return source


def _clip_box(box, width, height):
    x1, y1, x2, y2 = box
    x1 = float(np.clip(x1, 0, max(width - 1, 0)))
    y1 = float(np.clip(y1, 0, max(height - 1, 0)))
    x2 = float(np.clip(x2, 0, max(width - 1, 0)))
    y2 = float(np.clip(y2, 0, max(height - 1, 0)))

    if x2 <= x1:
        x2 = min(width - 1, x1 + 1.0)
    if y2 <= y1:
        y2 = min(height - 1, y1 + 1.0)

    return (x1, y1, x2, y2)


def _box_center(box):
    x1, y1, x2, y2 = box
    return np.array([(x1 + x2) / 2.0, (y1 + y2) / 2.0], dtype=float)


def _box_area(box):
    x1, y1, x2, y2 = box
    return max(float(x2 - x1), 0.0) * max(float(y2 - y1), 0.0)


def _box_size(box):
    x1, y1, x2, y2 = box
    return max(float(x2 - x1), 1.0), max(float(y2 - y1), 1.0)


def _measurement_variance(box):
    area = max(_box_area(box), 1.0)
    return float(np.clip(2500.0 / area, 0.8, 4.5))


def detect_people(model, frame, config):
    results = model.predict(
        frame,
        verbose=False,
        conf=float(config['conf_threshold']),
        iou=float(config['iou_threshold']),
        imgsz=int(config['input_size']),
        classes=[int(config['target_class_id'])]
    )[0]

    detections = []
    if results.boxes is None or len(results.boxes) == 0:
        return detections

    frame_h, frame_w = frame.shape[:2]
    for box in results.boxes:
        conf = float(box.conf[0])
        x1, y1, x2, y2 = map(float, box.xyxy[0].tolist())
        clipped_box = _clip_box((x1, y1, x2, y2), frame_w, frame_h)
        area = _box_area(clipped_box)
        if area < float(config['min_box_area']):
            continue

        detections.append({
            'box': clipped_box,
            'center': _box_center(clipped_box),
            'area': area,
            'conf': conf,
            'width': clipped_box[2] - clipped_box[0],
            'height': clipped_box[3] - clipped_box[1],
        })

    detections.sort(key=lambda item: item['conf'], reverse=True)
    return detections


class CandidateTrack:
    def __init__(self, track_id, detection, dt, frame_shape, config):
        self.track_id = int(track_id)
        self.frame_height = int(frame_shape[0])
        self.frame_width = int(frame_shape[1])
        self.config = config
        self.filter = KalmanFilter2D(
            T=dt,
            process_var=float(config['process_var']),
            meas_var=float(config['meas_var']),
            max_velocity=float(config['max_velocity'])
        )
        self.filter.x[:2] = np.array(detection['center'], dtype=float).reshape(2, 1)
        self.track_state = 'tentative'
        self.locked_frames = 1
        self.missed_frames = 0
        self.total_visible_frames = 1
        self.target_conf = float(detection['conf'])
        self.last_measurement = np.array(detection['center'], dtype=float)
        self.last_estimate = np.array(detection['center'], dtype=float)
        self.last_box = tuple(detection['box'])
        self.smoothed_box = tuple(detection['box'])
        self.trajectory = []
        self._append_trajectory(self.last_estimate)

    def _append_trajectory(self, center):
        if center is None:
            return
        point = (int(center[0]), int(center[1]))
        self.trajectory.append(point)
        max_trace_length = int(self.config['max_trace_length'])
        if len(self.trajectory) > max_trace_length:
            self.trajectory = self.trajectory[-max_trace_length:]

    def _smooth_box(self, box):
        raw_box = np.array(box, dtype=float)
        if self.smoothed_box is None:
            smoothed = raw_box
        else:
            alpha = float(self.config['box_smoothing_alpha'])
            smoothed = alpha * raw_box + (1.0 - alpha) * np.array(self.smoothed_box, dtype=float)
        return _clip_box(tuple(smoothed.tolist()), self.frame_width, self.frame_height)

    def _propagate_box(self, box, center):
        width, height = _box_size(box)
        cx, cy = center
        propagated = (
            cx - width / 2.0,
            cy - height / 2.0,
            cx + width / 2.0,
            cy + height / 2.0,
        )
        return _clip_box(propagated, self.frame_width, self.frame_height)

    def predict(self, dt):
        self.filter.set_dt(dt)
        prediction = self.filter.predict()
        self.last_estimate = np.array(prediction, dtype=float)
        if self.smoothed_box is not None:
            self.smoothed_box = self._propagate_box(self.smoothed_box, prediction)
        return self.last_estimate

    def apply_detection(self, detection):
        estimated_center, measurement_accepted = self.filter.correct(
            detection['center'],
            adaptive_meas_var=_measurement_variance(detection['box']),
            max_innovation=float(self.config['max_innovation'])
        )
        if not measurement_accepted:
            return False

        self.missed_frames = 0
        self.locked_frames += 1
        self.total_visible_frames += 1
        self.track_state = 'locked' if self.locked_frames >= int(self.config['min_lock_frames']) else 'tentative'
        self.target_conf = float(detection['conf'])
        self.last_measurement = np.array(detection['center'], dtype=float)
        self.last_estimate = np.array(estimated_center, dtype=float)
        self.last_box = tuple(detection['box'])
        self.smoothed_box = self._smooth_box(detection['box'])
        self._append_trajectory(self.last_estimate)
        return True

    def mark_prediction_only(self):
        self._append_trajectory(self.last_estimate)

    def mark_missed(self):
        self.missed_frames += 1
        self.target_conf = max(self.target_conf * 0.92, 0.05)
        self.track_state = 'lost'
        self._append_trajectory(self.last_estimate)

    def latest_box(self):
        if self.smoothed_box is not None:
            return self.smoothed_box
        return self.last_box

    def is_alive(self):
        return self.missed_frames <= int(self.config['candidate_max_age'])

    def is_primary_eligible(self):
        return self.missed_frames == 0 and self.track_state in ('tentative', 'locked')

    def to_summary(self, is_primary=False):
        center = None
        if self.last_estimate is not None:
            center = (float(self.last_estimate[0]), float(self.last_estimate[1]))

        box = self.latest_box()
        if box is not None:
            box = tuple(int(v) for v in box)

        return {
            'track_id': int(self.track_id),
            'is_primary': bool(is_primary),
            'track_state': self.track_state,
            'center': center,
            'box': box,
            'confidence': float(self.target_conf),
            'missed_frames': int(self.missed_frames),
            'locked_frames': int(self.locked_frames),
            'area': float(_box_area(self.latest_box())) if self.latest_box() is not None else 0.0,
        }


class MultiCandidatePrimaryTracker:
    def __init__(self, frame_shape, fps, config):
        self.frame_height = int(frame_shape[0])
        self.frame_width = int(frame_shape[1])
        self.frame_center = np.array([
            self.frame_width / 2.0,
            self.frame_height / 2.0
        ], dtype=float)
        self.frame_diag = float(np.hypot(self.frame_width, self.frame_height))
        self.frame_area = max(float(self.frame_width * self.frame_height), 1.0)
        self.fps = max(float(fps), 1.0)
        self.config = config
        self.tracks = {}
        self.primary_track_id = None
        self.next_track_id = 1

    def should_run_detection(self, frame_index):
        interval = int(self.config['detect_every_n_frames'])
        if frame_index <= 1:
            return True

        primary_track = self.tracks.get(self.primary_track_id)
        if primary_track is None or primary_track.track_state == 'lost':
            return True

        return frame_index % interval == 0

    def _create_track(self, detection, dt):
        if len(self.tracks) >= int(self.config['candidate_max_tracks']):
            removable_ids = [
                track_id for track_id, track in self.tracks.items()
                if track_id != self.primary_track_id
            ]
            if removable_ids:
                worst_id = max(
                    removable_ids,
                    key=lambda track_id: (
                        self.tracks[track_id].missed_frames,
                        -self.tracks[track_id].locked_frames
                    )
                )
                self.tracks.pop(worst_id, None)

        track = CandidateTrack(
            self.next_track_id,
            detection,
            dt,
            (self.frame_height, self.frame_width),
            self.config,
        )
        self.tracks[self.next_track_id] = track
        self.next_track_id += 1
        return track

    def _match_gate(self, track, detection):
        latest_box = track.latest_box() or detection['box']
        width, height = _box_size(latest_box)
        detection_extent = max(float(detection['width']), float(detection['height']))
        return max(
            float(self.config['candidate_match_distance_ratio']) * self.frame_diag,
            0.60 * max(width, height, detection_extent)
        )

    def _association_cost(self, track, detection):
        if track.last_estimate is None:
            predicted_center = detection['center']
        else:
            predicted_center = np.array(track.last_estimate, dtype=float)

        distance = float(np.linalg.norm(detection['center'] - predicted_center))
        if distance > self._match_gate(track, detection):
            return None

        track_box = track.latest_box() or detection['box']
        track_area = max(_box_area(track_box), 1.0)
        area_ratio = abs(np.log((detection['area'] + 1.0) / (track_area + 1.0)))
        cost = distance + area_ratio * 45.0 + track.missed_frames * 18.0 - detection['conf'] * 8.0
        return cost

    def _associate_detections(self, detections):
        if not self.tracks or not detections:
            return {}, list(self.tracks.keys()), list(range(len(detections)))

        candidate_pairs = []
        for track_id, track in self.tracks.items():
            for detection_idx, detection in enumerate(detections):
                cost = self._association_cost(track, detection)
                if cost is not None:
                    candidate_pairs.append((cost, track_id, detection_idx))

        candidate_pairs.sort(key=lambda item: item[0])
        matches = {}
        used_tracks = set()
        used_detections = set()

        for _, track_id, detection_idx in candidate_pairs:
            if track_id in used_tracks or detection_idx in used_detections:
                continue
            matches[track_id] = detection_idx
            used_tracks.add(track_id)
            used_detections.add(detection_idx)

        unmatched_tracks = [track_id for track_id in self.tracks.keys() if track_id not in used_tracks]
        unmatched_detections = [idx for idx in range(len(detections)) if idx not in used_detections]
        return matches, unmatched_tracks, unmatched_detections

    def _primary_selection_score(self, track):
        if track.last_estimate is None or track.latest_box() is None:
            return -1e9

        center_distance = float(np.linalg.norm(np.array(track.last_estimate, dtype=float) - self.frame_center))
        center_score = 1.0 - min(center_distance / self.frame_diag, 1.0)
        area_score = min(_box_area(track.latest_box()) / (self.frame_area * 0.22), 1.0)
        confidence_bonus = min(float(track.target_conf), 1.0)
        history_bonus = min(float(track.locked_frames) / 6.0, 1.0)

        return (
            float(self.config['primary_center_weight']) * center_score +
            float(self.config['primary_area_weight']) * area_score +
            0.10 * confidence_bonus +
            0.05 * history_bonus
        )

    def _refresh_primary_track(self):
        current_primary = self.tracks.get(self.primary_track_id)
        if current_primary is not None:
            if current_primary.missed_frames <= int(self.config['max_lost_frames']):
                return
            self.primary_track_id = None

        eligible_tracks = [track for track in self.tracks.values() if track.is_primary_eligible()]
        if not eligible_tracks:
            return

        best_track = max(eligible_tracks, key=self._primary_selection_score)
        self.primary_track_id = best_track.track_id

    def _prune_tracks(self):
        expired_ids = [track_id for track_id, track in self.tracks.items() if not track.is_alive()]
        for track_id in expired_ids:
            self.tracks.pop(track_id, None)
            if self.primary_track_id == track_id:
                self.primary_track_id = None

    def _sorted_candidate_summaries(self):
        summaries = []
        for track_id, track in self.tracks.items():
            summaries.append(track.to_summary(is_primary=(track_id == self.primary_track_id)))

        summaries.sort(
            key=lambda item: (
                0 if item['is_primary'] else 1,
                item['missed_frames'],
                -item['area'],
                item['track_id']
            )
        )
        return summaries

    def _build_alarm_info(self, candidate_targets):
        active_targets = [
            target for target in candidate_targets
            if target['missed_frames'] == 0 and target['track_state'] in ('tentative', 'locked')
        ]
        trigger_count = int(self.config.get('alarm_trigger_person_count', 1))
        triggered = len(active_targets) >= trigger_count
        alarm_info = {
            'triggered': triggered,
            'person_count': len(active_targets),
            'trigger_count': trigger_count,
            'message': (
                f"ALARM: detected {len(active_targets)} person(s)"
                if triggered else
                "No person detected"
            ),
            'targets': active_targets,
        }
        return active_targets, alarm_info

    def step(self, detections, dt, detection_performed):
        dt = max(float(dt), 1e-3)

        for track in self.tracks.values():
            track.predict(dt)

        if detection_performed:
            matches, unmatched_tracks, unmatched_detections = self._associate_detections(detections)

            for track_id, detection_idx in matches.items():
                track = self.tracks.get(track_id)
                if track is None:
                    continue
                accepted = track.apply_detection(detections[detection_idx])
                if not accepted:
                    track.mark_missed()
                    self._create_track(detections[detection_idx], dt)

            for track_id in unmatched_tracks:
                track = self.tracks.get(track_id)
                if track is not None:
                    track.mark_missed()

            for detection_idx in unmatched_detections:
                self._create_track(detections[detection_idx], dt)
        else:
            for track in self.tracks.values():
                track.mark_prediction_only()

        self._prune_tracks()
        self._refresh_primary_track()
        return self.get_state()

    def get_state(self):
        primary_track = self.tracks.get(self.primary_track_id)
        candidate_targets = self._sorted_candidate_summaries()
        detected_targets, alarm_info = self._build_alarm_info(candidate_targets)

        if primary_track is None:
            return {
                'track_state': 'searching',
                'is_locked': False,
                'missed_frames': 0,
                'locked_frames': 0,
                'target_center': None,
                'target_box': None,
                'confidence': 0.0,
                'trajectory': [],
                'primary_track_id': None,
                'primary_target': None,
                'candidate_targets': candidate_targets,
                'candidate_count': len(candidate_targets),
                'detected_targets': detected_targets,
                'alarm': alarm_info,
            }

        primary_summary = primary_track.to_summary(is_primary=True)
        return {
            'track_state': primary_track.track_state,
            'is_locked': primary_track.track_state == 'locked',
            'missed_frames': int(primary_track.missed_frames),
            'locked_frames': int(primary_track.locked_frames),
            'target_center': primary_summary['center'],
            'target_box': primary_summary['box'],
            'confidence': primary_summary['confidence'],
            'trajectory': list(primary_track.trajectory),
            'primary_track_id': int(primary_track.track_id),
            'primary_target': primary_summary,
            'candidate_targets': candidate_targets,
            'candidate_count': len(candidate_targets),
            'detected_targets': detected_targets,
            'alarm': alarm_info,
        }


def _draw_box(frame, box, color, label, thickness=2):
    if box is None:
        return

    x1, y1, x2, y2 = box
    cv2.rectangle(frame, (x1, y1), (x2, y2), color, thickness, cv2.LINE_AA)
    if label:
        cv2.putText(
            frame,
            label,
            (x1, max(18, y1 - 8)),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.5,
            color,
            max(1, thickness - 1),
            cv2.LINE_AA,
        )


def draw_tracking_overlay(frame, track_state, config):
    state_name = track_state['track_state']
    primary_track_id = track_state.get('primary_track_id')
    candidate_targets = track_state.get('candidate_targets', [])
    detected_targets = track_state.get('detected_targets', [])
    detected_ids = {target['track_id'] for target in detected_targets}

    state_color_map = {
        'searching': (128, 128, 128),
        'tentative': (0, 215, 255),
        'locked': (0, 255, 0),
        'lost': (0, 140, 255),
    }
    primary_color = state_color_map.get(state_name, (255, 255, 255))

    if bool(config.get('show_all_candidates', True)):
        for candidate in candidate_targets:
            candidate_id = candidate['track_id']
            if candidate_id == primary_track_id or candidate_id in detected_ids:
                continue
            candidate_box = candidate.get('box')
            candidate_label = f"C{candidate_id} {candidate['track_state']}"
            candidate_color = (120, 120, 120) if candidate.get('missed_frames', 0) > 0 else (180, 180, 80)
            _draw_box(frame, candidate_box, candidate_color, candidate_label, thickness=1)

    for target in detected_targets:
        target_id = target['track_id']
        if target_id == primary_track_id:
            continue

        target_box = target.get('box')
        target_confidence = float(target.get('confidence', 0.0))
        target_label = (
            f"PERSON#{target_id} | {target.get('track_state', 'detected').upper()} | {target_confidence:.2f}"
        )
        _draw_box(frame, target_box, (0, 220, 255), target_label, thickness=2)

        target_center = target.get('center')
        if target_center is not None:
            tx, ty = int(target_center[0]), int(target_center[1])
            cv2.circle(frame, (tx, ty), 4, (0, 220, 255), -1)

    trajectory = track_state.get('trajectory', [])
    if len(trajectory) > 1:
        for i in range(1, len(trajectory)):
            thickness = 2 if i >= len(trajectory) - 10 else 1
            cv2.line(frame, trajectory[i - 1], trajectory[i], primary_color, thickness)

    box = track_state.get('target_box')
    center = track_state.get('target_center')
    confidence = track_state.get('confidence', 0.0)

    if box is not None:
        label = f"PRIMARY#{primary_track_id} | {config['target_label']} | {state_name.upper()} | {confidence:.2f}"
        _draw_box(frame, box, primary_color, label, thickness=3)

    if center is not None:
        cx, cy = int(center[0]), int(center[1])
        cv2.circle(frame, (cx, cy), 5, primary_color, -1)
        cv2.circle(frame, (cx, cy), 9, primary_color, 1)

    status_text = (
        f"state={state_name} | primary={primary_track_id if primary_track_id is not None else '-'} | "
        f"detected={len(detected_targets)} | cand={track_state.get('candidate_count', 0)} | "
        f"lost={track_state.get('missed_frames', 0)}"
    )
    cv2.putText(
        frame,
        status_text,
        (16, 28),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.65,
        primary_color,
        2,
        cv2.LINE_AA,
    )

    alarm_info = track_state.get('alarm', {})
    alarm_triggered = bool(alarm_info.get('triggered', False))
    alarm_text = (
        f"ALARM ON | persons={alarm_info.get('person_count', 0)}"
        if alarm_triggered else
        "ALARM OFF | persons=0"
    )
    alarm_color = (0, 0, 255) if alarm_triggered else (180, 180, 180)
    cv2.putText(
        frame,
        alarm_text,
        (16, 56),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.72,
        alarm_color,
        2,
        cv2.LINE_AA,
    )
    return frame


def iterate_tracking_frames(source, tracking_config=None, output_video_path=None):
    config = resolve_tracking_config(tracking_config)
    normalized_source = _normalize_source(source)

    print(f"🚀 Loading YOLO model from {config['model_path']}...")
    model = YOLO(config['model_path'])

    cap = cv2.VideoCapture(normalized_source)
    if not cap.isOpened():
        raise RuntimeError(f"Cannot open video source: {normalized_source}")

    width = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
    height = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
    fps = float(cap.get(cv2.CAP_PROP_FPS))
    if fps <= 0:
        fps = float(config['fps_fallback'])
    dt = 1.0 / fps

    writer = None
    if output_video_path:
        output_dir = os.path.dirname(output_video_path)
        if output_dir:
            os.makedirs(output_dir, exist_ok=True)
        fourcc = cv2.VideoWriter_fourcc(*'mp4v')
        writer = cv2.VideoWriter(output_video_path, fourcc, fps, (width, height))

    tracker = MultiCandidatePrimaryTracker((height, width), fps, config)
    frame_count = 0

    try:
        while True:
            ret, frame = cap.read()
            if not ret:
                break

            frame_count += 1
            detection_performed = tracker.should_run_detection(frame_count)
            detections = detect_people(model, frame, config) if detection_performed else []
            track_state = tracker.step(detections, dt, detection_performed=detection_performed)
            annotated_frame = draw_tracking_overlay(frame.copy(), track_state, config)

            if writer is not None:
                writer.write(annotated_frame)

            yield annotated_frame, track_state, frame_count
    finally:
        cap.release()
        if writer is not None:
            writer.release()


def process_video_tracking(
    source,
    output_video_path,
    model_path='yolov8n.pt',
    target_class_id=0,
    target_label='Person',
    conf_threshold=0.45,
    max_trace_length=60,
    tracking_config=None,
):
    runtime_config = resolve_tracking_config(tracking_config)
    runtime_config.update({
        'model_path': model_path,
        'target_class_id': target_class_id,
        'target_label': target_label,
        'conf_threshold': conf_threshold,
        'max_trace_length': max_trace_length,
    })

    print(f"🎬 Multi-target alarm processing started: {source} -> Output: {output_video_path}")
    frame_count = 0
    last_state = None
    alarm_triggered = False
    max_person_count = 0
    first_alarm_frame = None

    try:
        for _, track_state, frame_count in iterate_tracking_frames(
            source,
            tracking_config=runtime_config,
            output_video_path=output_video_path,
        ):
            last_state = track_state
            current_alarm = track_state.get('alarm', {})
            current_person_count = int(current_alarm.get('person_count', 0))
            max_person_count = max(max_person_count, current_person_count)

            if current_alarm.get('triggered'):
                alarm_triggered = True
                if first_alarm_frame is None:
                    first_alarm_frame = frame_count

            if frame_count % 50 == 0:
                print(
                    f"Processed {frame_count} frames | "
                    f"alarm={current_alarm.get('triggered', False)} | "
                    f"persons={current_person_count} | "
                    f"cand={track_state.get('candidate_count', 0)}"
                )
    except Exception as exc:
        return False, {'message': str(exc), 'alarm': {'triggered': False, 'person_count': 0, 'targets': []}}

    final_state = last_state['track_state'] if last_state else 'searching'
    final_alarm = last_state.get('alarm', {
        'triggered': False,
        'person_count': 0,
        'message': 'No person detected',
        'targets': [],
    }) if last_state else {
        'triggered': False,
        'person_count': 0,
        'message': 'No person detected',
        'targets': [],
    }
    print(
        f"✅ Multi-target alarm processing completed. "
        f"Total frames: {frame_count}, final_state={final_state}, "
        f"alarm_triggered={alarm_triggered}, max_person_count={max_person_count}"
    )
    return True, {
        'message': 'Alarm detection completed!',
        'final_state': final_state,
        'alarm': final_alarm,
        'alarm_triggered': alarm_triggered,
        'max_person_count': max_person_count,
        'first_alarm_frame': first_alarm_frame,
        'candidate_count': last_state.get('candidate_count', 0) if last_state else 0,
        'primary_track_id': last_state.get('primary_track_id') if last_state else None,
    }


def generate_mjpeg_stream(source=0, tracking_config=None):
    try:
        for frame, _, _ in iterate_tracking_frames(source, tracking_config=tracking_config):
            ret, buffer = cv2.imencode('.jpg', frame)
            if not ret:
                continue

            frame_bytes = buffer.tobytes()
            yield (
                b'--frame\r\n'
                b'Content-Type: image/jpeg\r\n\r\n' + frame_bytes + b'\r\n'
            )
    except Exception as exc:
        print(f"❌ MJPEG stream failed: {exc}")
        return


if __name__ == "__main__":
    test_video = 'sample_video.mp4'
    output_video = 'Plots/video_results_yolo/output_test.mp4'
    if not os.path.exists('Plots/video_results_yolo'):
        os.makedirs('Plots/video_results_yolo')

    if os.path.exists(test_video):
        process_video_tracking(test_video, output_video)
    else:
        print(f"Test video {test_video} not found, skip test run.")
