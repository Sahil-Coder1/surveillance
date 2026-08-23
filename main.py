import cv2
import warnings
import math
import time
import threading
from concurrent.futures import ThreadPoolExecutor

# Suppress internal scikit-image warnings from InsightFace
warnings.filterwarnings("ignore", category=FutureWarning, module="insightface")

from camera.camera import Camera
from detectors.human_detector import Detector
from detectors.face_detector import FaceDetector
from detectors.pose_detector import PoseDetector
from tracking.tracker import TrackManager

# Activity Detectors
from detectors.activity.fall_detector import FallDetector
from detectors.activity.running_detector import RunningDetector
from detectors.activity.loitering_detector import LoiteringDetector
from detectors.activity.pose_state_detector import PoseStateDetector
from detectors.activity.fighting_detector import FightingDetector

from config import *

class SharedState:
    def __init__(self):
        self.lock = threading.Lock()
        self.person_tracks = {}
        self.face_boxes = {}
        self.face_results = None
        self.person_results = None
        self.active_events = []
        self.pose_states = {}


def tracking_worker(camera, person_detector, pose_detector, face_detector, track_manager, executor, pending_recognitions,
                   fall_detector, running_detector, loitering_detector, pose_state_detector, fighting_detector,
                   shared_state, tracking_flags):
    
    while tracking_flags["running"]:
        frame = camera.get_frame()
        if frame is None:
            time.sleep(0.01)
            continue
            
        # Use person detector for robust bounding box tracking
        person_results = person_detector.track(frame)
        face_results = face_detector.detect(frame)

        # Extract active person track locations
        person_tracks = {}
        current_track_ids = []
        landmarks_dict = {}
        
        # We need RGB frame for MediaPipe
        rgb_frame = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
        h, w = frame.shape[:2]
        
        if person_results and len(person_results) > 0 and person_results[0].boxes is not None:
            boxes = person_results[0].boxes
            for idx, box in enumerate(boxes):
                if box.id is not None:
                    track_id = int(box.id[0])
                    x1, y1, x2, y2 = map(int, box.xyxy[0])
                    person_tracks[track_id] = (x1, y1, x2, y2)
                    current_track_ids.append(track_id)
                    
                    # Run MediaPipe Pose on cropped person
                    pad = 10
                    px1 = max(0, x1 - pad)
                    py1 = max(0, y1 - pad)
                    px2 = min(w, x2 + pad)
                    py2 = min(h, y2 + pad)
                    crop_w = px2 - px1
                    crop_h = py2 - py1
                    
                    if crop_w > 0 and crop_h > 0:
                        crop = rgb_frame[py1:py2, px1:px2]
                        pose_results = pose_detector.detect_crop(crop)
                        
                        if pose_results.pose_landmarks and len(pose_results.pose_landmarks) > 0:
                            class LandmarkDummy:
                                def __init__(self, x, y, visibility):
                                    self.x = x
                                    self.y = y
                                    self.visibility = visibility
                            
                            mapped_landmarks = [None] * 33
                            for i, lm in enumerate(pose_results.pose_landmarks[0]):
                                mapped_landmarks[i] = LandmarkDummy(lm.x, lm.y, getattr(lm, 'visibility', 1.0))
                                
                            landmarks_dict[track_id] = mapped_landmarks

        track_manager.update_tracks(current_track_ids)

        # ----------------------------------------------------
        # Run Activity Detection
        # ----------------------------------------------------
        active_events = []
        pose_states = {}
        velocities_dict = {}

        for track_id, (x1, y1, x2, y2) in person_tracks.items():
            landmarks = landmarks_dict.get(track_id)

            # 1. Update running detector and get scale-invariant speed
            run_event = running_detector.detect((x1, y1, x2, y2), track_id)
            velocity = running_detector.get_velocity(track_id)
            velocities_dict[track_id] = velocity
            if run_event:
                active_events.append(run_event)

            # 2. Detect walking/standing/sitting/running state
            pose_state = pose_state_detector.detect_state(landmarks, velocity)
            pose_states[track_id] = pose_state

            # 3. Detect Fall
            fall_event = fall_detector.detect(landmarks, (x1, y1, x2, y2), track_id)
            if fall_event:
                active_events.append(fall_event)

            # 4. Detect Loitering
            loitering_event = loitering_detector.detect((x1, y1, x2, y2), track_id)
            if loitering_event:
                active_events.append(loitering_event)

        # 5. Detect Fighting (Pairs interaction check)
        fight_events = fighting_detector.detect(person_tracks, velocities_dict, landmarks_dict)
        active_events.extend(fight_events)

        # Clean up tracker memory for dead tracks
        running_detector.clean_inactive_tracks(current_track_ids)
        loitering_detector.clean_inactive_tracks(current_track_ids)
        fighting_detector.clean_inactive_tracks(current_track_ids)

        # Match detected face boxes to person tracks
        face_boxes = {}
        if face_results is not None and len(face_results) > 0:
            for face in face_results:
                x, y, w, h = map(int, face[0:4])
                fx1, fy1 = x, y
                fx2, fy2 = x + w, y + h
                track_id = track_manager.match_face_to_track((fx1, fy1, fx2, fy2), person_tracks)
                if track_id is not None:
                    face_boxes[track_id] = (fx1, fy1, fx2, fy2)

        # ----------------------------------------------------
        # Run Face Recognition (non-blocking asynchronous thread pool on CPU)
        # ----------------------------------------------------
        for track_id, (fx1, fy1, fx2, fy2) in face_boxes.items():
            if track_id not in pending_recognitions:
                if track_manager.should_recognize(track_id):
                    frame_copy = frame.copy()
                    pending_recognitions.add(track_id)
                    now = time.time()
                    
                    def recognize_task(tid, f_img, bbox, t_time):
                        try:
                            r_name, r_conf = face_detector.recognize_face(f_img, bbox)
                            return tid, r_name, r_conf, t_time
                        except Exception:
                            return tid, "Unknown", 0, t_time
                            
                    future = executor.submit(recognize_task, track_id, frame_copy, (fx1, fy1, fx2, fy2), now)
                    
                    def make_callback(tid):
                        def callback(fut):
                            try:
                                tid_res, name_res, conf_res, t_time_res = fut.result()
                                track_manager.increment_attempts(tid_res)
                                track_manager.cache_identity(tid_res, name_res, conf_res, name_res != "Unknown")
                                track_manager.last_attempt_time[tid_res] = t_time_res
                            except Exception:
                                pass
                            finally:
                                pending_recognitions.discard(tid)
                        return callback
                        
                    future.add_done_callback(make_callback(track_id))

        # Push to Shared State
        with shared_state.lock:
            shared_state.person_tracks = person_tracks
            shared_state.face_boxes = face_boxes
            shared_state.face_results = face_results
            shared_state.person_results = person_results
            shared_state.active_events = active_events
            shared_state.pose_states = pose_states


def main():

    camera = Camera(CAMERA_SOURCE, mirror=USE_WEBCAM)
    camera.start()

    person_detector = Detector(
        model_path=MODEL_PATH,
        imgsz=IMG_SIZE,
        conf=CONFIDENCE,
        classes=[PERSON_CLASS]
    )

    face_detector = FaceDetector(
        model_path=YUNET_MODEL_PATH,
        conf=FACE_CONFIDENCE
    )

    pose_detector = PoseDetector(
        model_path="models/pose_landmarker_lite.task"
    )

    track_manager = TrackManager()

    # Thread Pool for non-blocking asynchronous face recognition on CPU
    executor = ThreadPoolExecutor(max_workers=1)
    pending_recognitions = set()

    # Initialize Activity Detectors
    fall_detector = FallDetector()
    running_detector = RunningDetector()
    loitering_detector = LoiteringDetector()
    pose_state_detector = PoseStateDetector()
    fighting_detector = FightingDetector()

    shared_state = SharedState()
    tracking_flags = {"running": True}
    
    tracking_thread = threading.Thread(
        target=tracking_worker,
        args=(camera, person_detector, pose_detector, face_detector, track_manager, executor, pending_recognitions,
              fall_detector, running_detector, loitering_detector, pose_state_detector, fighting_detector,
              shared_state, tracking_flags),
        daemon=True
    )
    tracking_thread.start()

    cv2.namedWindow(WINDOW_NAME, cv2.WINDOW_NORMAL)
    cv2.resizeWindow(
        WINDOW_NAME,
        WINDOW_WIDTH,
        WINDOW_HEIGHT
    )
    
    while True:

        frame = camera.get_frame()

        if frame is None:
            time.sleep(0.01)
            continue

        annotated_frame = frame.copy()
        
        # Read from shared state
        with shared_state.lock:
            s_person_tracks = shared_state.person_tracks
            s_face_results = shared_state.face_results
            s_person_results = shared_state.person_results
            s_active_events = shared_state.active_events
            s_pose_states = shared_state.pose_states
            s_face_boxes = shared_state.face_boxes

        # ----------------------------------------------------
        # Draw Person tracks with Name and Pose State
        # ----------------------------------------------------
        for track_id, (x1, y1, x2, y2) in s_person_tracks.items():
            name = "Unknown"
            conf_pct = 0
            identity = track_manager.get_identity(track_id)
            if identity is not None:
                name = identity["name"]
                conf_pct = identity["confidence_pct"]

            pose_state = s_pose_states.get(track_id, "Standing")

            # Determine color and text label
            if name != "Unknown":
                label = f"Person #{track_id}: {name} ({conf_pct}%) [{pose_state}]"
                color = (0, 255, 0)
            else:
                label = f"Person #{track_id}: Unknown [{pose_state}]"
                color = (0, 0, 255)

            # Draw bbox
            cv2.rectangle(annotated_frame, (x1, y1), (x2, y2), color, 2)
            cv2.putText(
                annotated_frame,
                label,
                (x1, y1 - 10),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.6,
                color,
                2,
                cv2.LINE_AA,
            )

        # ----------------------------------------------------
        # Draw Face bboxes
        # ----------------------------------------------------
        if s_face_results is not None and len(s_face_results) > 0:
            # Face boxes are used for recognition but we skip drawing them here
            # to avoid duplicate labels, since the person track already shows the name.
            pass

        # ----------------------------------------------------
        # Render Display
        # ----------------------------------------------------
        display = cv2.resize(
            annotated_frame,
            (
                WINDOW_WIDTH,
                WINDOW_HEIGHT
            )
        )

        # Draw Active Event Alert Banners
        alert_y = 180
        shown_alerts = set()
        for event in s_active_events:
            event_type = event["event_type"]
            tid = event["track_id"]
            alert_text = f"ALERT: {event_type.upper()} DETECTED (ID: {tid})"
            if alert_text in shown_alerts:
                continue
            shown_alerts.add(alert_text)
            
            # Semi-transparent overlay box
            overlay = display.copy()
            cv2.rectangle(overlay, (20, alert_y - 20), (550, alert_y + 15), (0, 0, 255), -1)
            cv2.addWeighted(overlay, 0.6, display, 0.4, 0, display)
            
            cv2.putText(
                display,
                alert_text,
                (35, alert_y),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.7,
                (255, 255, 255),
                2,
                cv2.LINE_AA
            )
            alert_y += 45

        draw_system_info(
            display,
            camera,
            person_detector,
            s_person_results
        )

        cv2.imshow(
            WINDOW_NAME,
            display
        )

        if cv2.waitKey(1) & 0xFF == ord("q"):
            tracking_flags["running"] = False
            break

    tracking_thread.join(timeout=1.0)
    camera.stop()
    executor.shutdown(wait=False)
    cv2.destroyAllWindows()


def draw_system_info(
    frame,
    camera,
    detector,
    person_results
):

    camera_fps = camera.get_fps()
    detection_fps = detector.get_detection_fps()
    inference_ms = detector.get_inference_time()

    person_count = 0
    if person_results and len(person_results) > 0 and person_results[0].boxes is not None:
        person_count = len(person_results[0].boxes)

    info = [
        f"Camera FPS : {camera_fps:.1f}",
        f"Detection FPS : {detection_fps:.1f}",
        f"Inference : {inference_ms:.1f} ms",
        f"Persons : {person_count}"
    ]

    y = 40
    for text in info:
        cv2.putText(
            frame,
            text,
            (20, y),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.8,
            (0, 255, 0),
            2,
            cv2.LINE_AA
        )
        y += 35


if __name__ == "__main__":
    main()
