import time
from typing import Dict, Any, Optional

class FallDetector:
    """
    Detects if a tracked person has fallen based on bounding box aspect ratio
    and MediaPipe Pose landmark alignments.
    """
    def __init__(self, aspect_ratio_threshold: float = 0.85, vertical_span_threshold: float = 0.4):
        self.aspect_ratio_threshold = aspect_ratio_threshold
        self.vertical_span_threshold = vertical_span_threshold
        # Keep track of when a fall was first detected to prevent transient noise
        # track_id -> first_detected_time
        self.fall_start_time: Dict[int, float] = {}

    def detect(self, landmarks, bbox, track_id: int) -> Optional[dict]:
        """
        Detects fall event.
        landmarks: MediaPipe pose landmarks (list of normalized landmarks).
        bbox: (x1, y1, x2, y2) absolute coordinates of the person.
        """
        x1, y1, x2, y2 = bbox
        width = x2 - x1
        height = y2 - y1
        if width <= 0 or height <= 0:
            return None

        aspect_ratio = height / width
        
        # Heuristic 1: Bounding box is wider than tall (horizontal body)
        is_horizontal_box = aspect_ratio < self.aspect_ratio_threshold

        # Heuristic 2: Check joint layout if pose landmarks are available
        is_lying_pose = False
        if landmarks is not None and len(landmarks) > 28:
            # MediaPipe Pose landmarks:
            # Left/Right Shoulder = 11, 12
            # Left/Right Hip = 23, 24
            # Left/Right Ankle = 27, 28
            try:
                shoulder_y = (landmarks[11].y + landmarks[12].y) / 2.0
                hip_y = (landmarks[23].y + landmarks[24].y) / 2.0
                ankle_y = (landmarks[27].y + landmarks[28].y) / 2.0
                
                # In normal standing pose, vertical span from shoulder to ankle is large (~0.7 to 0.9 of crop height).
                # If they lie down, the vertical span in the crop becomes small since crop is horizontal.
                vertical_span = abs(ankle_y - shoulder_y)
                
                # Also check horizontal span of hips/shoulders to ankles
                shoulder_x = (landmarks[11].x + landmarks[12].x) / 2.0
                ankle_x = (landmarks[27].x + landmarks[28].x) / 2.0
                horizontal_span = abs(ankle_x - shoulder_x)
                
                if vertical_span < self.vertical_span_threshold and horizontal_span > 0.3:
                    is_lying_pose = True
            except Exception:
                pass

        # If either heuristic triggers, count as a potential fall
        if is_horizontal_box or is_lying_pose:
            now = time.time()
            if track_id not in self.fall_start_time:
                self.fall_start_time[track_id] = now
            
            # Require the fall state to persist for at least 0.5s to filter out jumping/sitting down fast
            elapsed = now - self.fall_start_time[track_id]
            if elapsed >= 0.5:
                return {
                    "event_type": "Fall",
                    "track_id": track_id,
                    "confidence": 0.85 if is_lying_pose and is_horizontal_box else 0.6,
                    "timestamp": now,
                    "metadata": {
                        "aspect_ratio": round(aspect_ratio, 2),
                        "duration": round(elapsed, 1)
                    }
                }
        else:
            # Reset detection timer if they stand up
            if track_id in self.fall_start_time:
                del self.fall_start_time[track_id]

        return None
