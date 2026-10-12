"""
Asynchronous Multi-Threaded Surveillance AI Processing Engine.
"""

import time
import threading
import logging
from concurrent.futures import ThreadPoolExecutor
from typing import Set, Any, Dict
import numpy as np

from config import model_config, storage_config
from core.state import AIState
from database.db_manager import DatabaseManager
from detectors.yolo_tracker import YoloTracker
from detectors.weapon_detector import WeaponDetector
from detectors.face_detector import FaceDetector
from detectors.activity.pipeline import ActivityPipeline
from tracking.tracker import TrackManager

logger = logging.getLogger("Surveillance.Engine")


class SurveillanceEngine:
    """Coordinates YOLOv11 Pose, Face Recognition, Weapon Inference, and Activity Analytics."""

    def __init__(self, state: AIState, max_workers: int = 2):
        self.state = state
        self.executor = ThreadPoolExecutor(max_workers=max_workers, thread_name_prefix="FaceRecogWorker")
        self.pending_recognitions: Set[Any] = set()

        logger.info("Initializing neural network subsystems...")
        self.yolo_tracker = YoloTracker(
            model_path=model_config.yolo_pose_path,
            imgsz=model_config.pose_img_size,
            conf=model_config.pose_confidence
        )
        self.weapon_detector = WeaponDetector(
            model_path=model_config.weapon_model_path,
            imgsz=model_config.weapon_img_size,
            conf=model_config.weapon_confidence
        )
        self.face_detector = FaceDetector(
            model_path=model_config.yunet_model_path,
            conf=model_config.face_confidence
        )
        self.track_manager = TrackManager()
        self.activity_pipeline = ActivityPipeline()
        self.db_manager = DatabaseManager(
            uri=storage_config.mongo_uri,
            db_name=storage_config.mongo_db_name
        )

        self._worker_thread: threading.Thread = None
        self._last_processed_id: int = -1
        self._previous_tracks: dict = {}
        self._last_ai_time: float = time.time()
        self._frame_count: int = 0
        # Smart entry & incident lifecycle tracking
        self._person_last_seen: Dict[str, float] = {}
        self._active_person_sessions: Set[str] = set()
        self._logged_entry_tracks: Set[Any] = set()
        self._active_event_episodes: Dict[str, Dict[str, Any]] = {}

    def start(self):
        """Spawns background AI processing thread."""
        self._worker_thread = threading.Thread(target=self._ai_worker_loop, daemon=True)
        self._worker_thread.start()
        logger.info("Surveillance AI Engine worker thread started.")

    def stop(self):
        """Terminates engine threads and shuts down threadpool."""
        self.state.is_running = False
        if self._worker_thread and self._worker_thread.is_alive():
            self._worker_thread.join(timeout=1.0)
        self.executor.shutdown(wait=False)

    def _ai_worker_loop(self):
        while self.state.is_running:
            frame, fid = self.state.get_frame_for_ai()
            if frame is None or fid == self._last_processed_id:
                time.sleep(0.005)
                continue

            self._last_processed_id = fid
            self._frame_count += 1
            current_time = time.time()
            dt = current_time - self._last_ai_time if self._last_ai_time > 0 else 0.2
            self._last_ai_time = current_time

            # 1. YOLO Pose Tracking & Keypoint Extraction
            new_tracks = {}
            keypoints_dict = {}
            person_results = self.yolo_tracker.track(frame)

            if person_results and len(person_results) > 0 and person_results[0].boxes is not None:
                res = person_results[0]
                boxes = res.boxes
                keypoints = res.keypoints

                for i in range(len(boxes)):
                    box = boxes[i]
                    if box.id is not None:
                        track_id = int(box.id[0])
                        x1, y1, x2, y2 = map(int, box.xyxy[0])
                        new_tracks[track_id] = (x1, y1, x2, y2)

                        if keypoints is not None and keypoints.xy is not None:
                            try:
                                kp = keypoints.xy[i].cpu().numpy()
                                if hasattr(keypoints, "conf") and keypoints.conf is not None:
                                    conf = keypoints.conf[i].cpu().numpy()
                                    kp = np.concatenate((kp, conf[:, np.newaxis]), axis=1)
                                keypoints_dict[track_id] = kp
                            except Exception:
                                pass

            # Compute velocities for dead-reckoning extrapolation
            track_velocities = {}
            if dt > 0:
                for tid, (x1, y1, x2, y2) in new_tracks.items():
                    if tid in self._previous_tracks:
                        px1, py1, px2, py2 = self._previous_tracks[tid]
                        vx = ((x1 - px1) + (x2 - px2)) / (2.0 * dt)
                        vy = ((y1 - py1) + (y2 - py2)) / (2.0 * dt)
                        track_velocities[tid] = (vx, vy)
                    else:
                        track_velocities[tid] = (0.0, 0.0)

            self._previous_tracks = dict(new_tracks)

            # 2. Face Detection & Recognition Dispatch
            face_results = self.face_detector.detect(frame)
            face_detections = []
            active_face_ids = []

            if face_results is not None and len(face_results) > 0:
                fh, fw = frame.shape[:2]
                for idx, face in enumerate(face_results):
                    x, y, w, h = map(int, face[0:4])
                    fx1, fy1, fx2, fy2 = max(0, x), max(0, y), min(fw, x + w), min(fh, y + h)
                    if (fx2 - fx1) < 15 or (fy2 - fy1) < 15:
                        continue

                    tid = self.track_manager.match_face_to_track((fx1, fy1, fx2, fy2), new_tracks)
                    target_id = tid if tid is not None else f"face_{idx}"
                    active_face_ids.append(target_id)

                    identity = self.track_manager.get_identity(target_id)
                    name = identity["name"] if identity else "Unknown"
                    conf_pct = identity["confidence_pct"] if identity else 0

                    face_detections.append({
                        "bbox": (fx1, fy1, fx2, fy2),
                        "name": name,
                        "conf_pct": conf_pct,
                        "track_id": target_id
                    })

                    if target_id not in self.pending_recognitions and self.track_manager.should_recognize(target_id):
                        frame_copy = frame.copy()
                        self.pending_recognitions.add(target_id)
                        self._dispatch_recognition(target_id, frame_copy, (fx1, fy1, fx2, fy2))

            # Maintain active track cache
            self.track_manager.update_tracks(list(new_tracks.keys()) + active_face_ids)

            # 3. Weapon Detection (Sampled periodically)
            weapon_res = None
            if self._frame_count % model_config.weapon_check_interval == 0:
                weapon_res = self.weapon_detector.detect(frame)

            # 4. Activity Analytics Pipeline
            pose_states, active_events = self.activity_pipeline.process(new_tracks, keypoints_dict)

            # Add weapon detection alerts if triggered
            if weapon_res and len(weapon_res) > 0 and weapon_res[0].boxes is not None:
                for box in weapon_res[0].boxes:
                    conf = float(box.conf[0])
                    if conf >= model_config.weapon_confidence:
                        cls_id = int(box.cls[0])
                        class_name = weapon_res[0].names[cls_id]
                        w_box = tuple(map(int, box.xyxy[0].tolist()))

                        # Associate with closest person holding or near weapon
                        wx1, wy1, wx2, wy2 = w_box
                        wcx, wcy = (wx1 + wx2) / 2.0, (wy1 + wy2) / 2.0
                        assigned_tid = "N/A"
                        min_dist = float("inf")
                        for pid, (px1, py1, px2, py2) in new_tracks.items():
                            exp_pad = int((px2 - px1) * 0.45)
                            if (px1 - exp_pad) <= wcx <= (px2 + exp_pad) and (py1 - exp_pad) <= wcy <= (py2 + exp_pad):
                                pcx, pcy = (px1 + px2) / 2.0, (py1 + py2) / 2.0
                                dist = (wcx - pcx) ** 2 + (wcy - pcy) ** 2
                                if dist < min_dist:
                                    min_dist = dist
                                    assigned_tid = pid

                        active_events.append({
                            "event_type": f"Weapon ({class_name.upper()})",
                            "track_id": assigned_tid,
                            "confidence": conf,
                            "bbox": w_box,
                            "timestamp": current_time
                        })

            # Log security anomaly events ONCE per incident episode (no redundant spam)
            if self.db_manager.online:
                current_active_keys = set()
                if active_events:
                    for ev in active_events:
                        ev_type = ev.get("event_type", "ANOMALY")
                        ev_tid = ev.get("track_id", "N/A")
                        ev_key = f"{ev_type}_{ev_tid}"
                        current_active_keys.add(ev_key)

                        ev_bbox = ev.get("bbox")
                        if ev_bbox is None:
                            try:
                                if isinstance(ev_tid, int) and ev_tid in new_tracks:
                                    ev_bbox = new_tracks[ev_tid]
                                elif "involved_tracks" in ev.get("metadata", {}):
                                    inv = ev["metadata"]["involved_tracks"]
                                    boxes = [new_tracks[t] for t in inv if t in new_tracks]
                                    if boxes:
                                        ev_bbox = (
                                            min(b[0] for b in boxes),
                                            min(b[1] for b in boxes),
                                            max(b[2] for b in boxes),
                                            max(b[3] for b in boxes)
                                        )
                            except Exception:
                                pass

                        episode = self._active_event_episodes.get(ev_key)
                        if episode is None:
                            # 1. Brand new activity incident: log ONCE with snapshot evidence
                            self._active_event_episodes[ev_key] = {
                                "active": True,
                                "first_seen": current_time,
                                "last_seen": current_time
                            }
                            self.db_manager.log_event(
                                event_type=ev_type,
                                track_id=ev_tid,
                                confidence=ev.get("confidence", 0.0),
                                details=ev.get("metadata", {}),
                                frame=frame,
                                bbox=ev_bbox
                            )
                            logger.info(f"🚨 Recorded security event: {ev_type} (Track #{ev_tid})")
                        else:
                            # 2. Incident is ongoing: update heartbeat without redundant DB snapshots
                            episode["last_seen"] = current_time
                            if not episode.get("active", False):
                                # Re-occurred after ending: check minimum 45s cooldown
                                if current_time - episode.get("ended_time", 0.0) >= 45.0:
                                    episode["active"] = True
                                    episode["first_seen"] = current_time
                                    self.db_manager.log_event(
                                        event_type=ev_type,
                                        track_id=ev_tid,
                                        confidence=ev.get("confidence", 0.0),
                                        details=ev.get("metadata", {}),
                                        frame=frame,
                                        bbox=ev_bbox
                                    )
                                    logger.info(f"🚨 Recorded new security event: {ev_type} (Track #{ev_tid})")

                # Deactivate finished incident episodes and clean stale memory
                for key, episode in list(self._active_event_episodes.items()):
                    if key not in current_active_keys:
                        if episode.get("active", False):
                            if current_time - episode.get("last_seen", 0.0) >= 3.0:
                                episode["active"] = False
                                episode["ended_time"] = current_time
                        elif current_time - episode.get("ended_time", 0.0) > 180.0:
                            del self._active_event_episodes[key]

            # Prune departed person sessions (person left frame for > 60s)
            for p_name in list(self._active_person_sessions):
                if current_time - self._person_last_seen.get(p_name, 0.0) > 60.0:
                    self._active_person_sessions.discard(p_name)

            # Publish updated AI inference state
            self.state.update_ai_results(
                person_tracks=new_tracks,
                face_detections=face_detections,
                keypoints_dict=keypoints_dict,
                track_velocities=track_velocities,
                pose_states=pose_states,
                active_events=active_events,
                timestamp=current_time
            )

    def _dispatch_recognition(self, tid: Any, frame_img: np.ndarray, bbox: tuple):
        self.track_manager.increment_attempts(tid)

        def task():
            try:
                return tid, *self.face_detector.recognize_face(frame_img, bbox)
            except Exception:
                return tid, "Unknown", 0

        def callback(fut):
            try:
                t_id, name, conf = fut.result()
                is_recognized = (name != "Unknown")
                self.track_manager.cache_identity(t_id, name, conf, is_recognized)

                # Log ONCE when user comes into frame for this presence session
                if is_recognized and self.db_manager.online:
                    now = time.time()
                    last_seen = self._person_last_seen.get(name, 0.0)
                    is_in_active_session = (name in self._active_person_sessions) or (now - last_seen < 60.0)

                    if not is_in_active_session:
                        # User arrived into frame: take and record snapshot ONCE
                        self._active_person_sessions.add(name)
                        self._person_last_seen[name] = now
                        self._logged_entry_tracks.add(t_id)

                        stu_id = next(
                            (m.get("student_id") for m in getattr(self.face_detector.faiss_store, "metadata", []) if m.get("name") == name),
                            str(t_id)
                        )
                        self.db_manager.log_access(
                            student_id=stu_id,
                            name=name,
                            confidence_pct=conf,
                            frame=frame_img,
                            bbox=bbox
                        )
                        logger.info(f"👤 Logged user arrival: {name} ({stu_id})")
                    else:
                        # Already logged for this session: update timestamp without duplicating snapshot
                        self._active_person_sessions.add(name)
                        self._person_last_seen[name] = now
            except Exception:
                pass
            finally:
                self.pending_recognitions.discard(tid)

        try:
            future = self.executor.submit(task)
            future.add_done_callback(callback)
        except RuntimeError:
            self.pending_recognitions.discard(tid)
