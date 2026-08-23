import math
from typing import Optional, List

class PoseStateDetector:
    """
    Detects Sitting, Standing, Walking, and Running states using joint angles
    and track velocities.
    """
    def __init__(self, walk_threshold: float = 0.15, run_threshold: float = 0.85):
        self.walk_threshold = walk_threshold
        self.run_threshold = run_threshold

    def calculate_angle(self, p1, p2, p3) -> float:
        """
        Calculate the angle at p2 (between vector p1->p2 and p2->p3) in degrees.
        """
        x1, y1 = p1.x - p2.x, p1.y - p2.y
        x2, y2 = p3.x - p2.x, p3.y - p2.y
        
        dot = x1 * x2 + y1 * y2
        mag1 = math.sqrt(x1 * x1 + y1 * y1)
        mag2 = math.sqrt(x2 * x2 + y2 * y2)
        
        if mag1 == 0 or mag2 == 0:
            return 180.0
            
        cos_theta = dot / (mag1 * mag2)
        cos_theta = max(-1.0, min(1.0, cos_theta))
        return math.degrees(math.acos(cos_theta))

    def detect_state(self, landmarks, velocity: float) -> str:
        """
        Detects the current state of a person.
        landmarks: list of normalized landmarks from MediaPipe Pose.
        velocity: scale-invariant velocity (body heights per second) from RunningDetector.
        """
        # Default fallback states based on speed
        speed_state = "Standing"
        if velocity > self.run_threshold:
            speed_state = "Running"
        elif velocity > self.walk_threshold:
            speed_state = "Walking"

        if landmarks is None or len(landmarks) < 29:
            return speed_state

        try:
            # MediaPipe Pose landmarks:
            # LEFT_SHOULDER = 11, RIGHT_SHOULDER = 12
            # LEFT_HIP = 23, RIGHT_HIP = 24
            # LEFT_KNEE = 25, RIGHT_KNEE = 26
            # LEFT_ANKLE = 27, RIGHT_ANKLE = 28
            
            # Use left side by default, fallback to right if left visibility is low
            left_visibility = (landmarks[11].visibility + landmarks[23].visibility + landmarks[25].visibility) / 3.0
            right_visibility = (landmarks[12].visibility + landmarks[24].visibility + landmarks[26].visibility) / 3.0
            
            if left_visibility > right_visibility:
                shoulder = landmarks[11]
                hip = landmarks[23]
                knee = landmarks[25]
                ankle = landmarks[27]
            else:
                shoulder = landmarks[12]
                hip = landmarks[24]
                knee = landmarks[26]
                ankle = landmarks[28]

            # Calculate hip joint angle (torso to thigh)
            hip_angle = self.calculate_angle(shoulder, hip, knee)
            # Calculate knee joint angle (thigh to calf)
            knee_angle = self.calculate_angle(hip, knee, ankle)

            # Sitting Heuristic: Hip is bent (~70 to ~125 degrees) AND Knee is bent (typically < 140 degrees)
            is_sitting = (65.0 < hip_angle < 130.0) and (knee_angle < 145.0)

            if is_sitting:
                return "Sitting"

        except Exception:
            pass

        return speed_state
