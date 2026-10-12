"""
Thread-safe AI Pipeline State & Dead-Reckoning Extrapolator.
"""

import time
import threading
from typing import Dict, List, Tuple, Optional, Any
import numpy as np


class AIState:
    """Holds shared state between the asynchronous AI worker thread and the rendering loop."""

    def __init__(self):
        self.lock = threading.Lock()
        self.latest_frame: Optional[np.ndarray] = None
        self.frame_id: int = 0
        self.is_running: bool = True

        self.person_tracks: Dict[int, Tuple[int, int, int, int]] = {}
        self.face_detections: List[Dict[str, Any]] = []
        self.keypoints_dict: Dict[int, np.ndarray] = {}
        self.track_velocities: Dict[int, Tuple[float, float]] = {}
        self.pose_states: Dict[int, str] = {}
        self.active_events: List[Dict[str, Any]] = []
        self.keyframe_time: float = time.time()

    def update_frame(self, frame: np.ndarray):
        """Supplies a new camera frame from the main loop."""
        with self.lock:
            self.latest_frame = frame
            self.frame_id += 1

    def get_frame_for_ai(self) -> Tuple[Optional[np.ndarray], int]:
        """Fetches the latest frame for AI processing."""
        with self.lock:
            return (self.latest_frame, self.frame_id) if self.latest_frame is not None else (None, 0)

    def update_ai_results(
        self,
        person_tracks: Dict[int, Tuple[int, int, int, int]],
        face_detections: List[Dict[str, Any]],
        keypoints_dict: Dict[int, np.ndarray],
        track_velocities: Dict[int, Tuple[float, float]],
        pose_states: Dict[int, str],
        active_events: List[Dict[str, Any]],
        timestamp: float
    ):
        """Atomically publishes new inference outputs from the AI worker."""
        with self.lock:
            self.person_tracks = person_tracks
            self.face_detections = face_detections
            self.keypoints_dict = keypoints_dict
            self.track_velocities = track_velocities
            self.pose_states = pose_states
            self.active_events = active_events
            self.keyframe_time = timestamp

    def get_render_state(self, frame_shape: Tuple[int, int]) -> Tuple[Dict[int, Tuple[int, int, int, int]], List[Dict[str, Any]], List[Dict[str, Any]], Dict[int, str]]:
        """Projects tracks using velocity dead-reckoning for smooth 60 FPS rendering."""
        now = time.time()
        with self.lock:
            tracks = dict(self.person_tracks)
            faces = list(self.face_detections)
            velocities = dict(self.track_velocities)
            events = list(self.active_events)
            poses = dict(self.pose_states)
            k_time = self.keyframe_time

        elapsed = now - k_time
        h, w = frame_shape[:2]
        interpolated = {}

        for tid, (x1, y1, x2, y2) in tracks.items():
            vx, vy = velocities.get(tid, (0.0, 0.0))
            dx, dy = int(vx * elapsed), int(vy * elapsed)
            nx1 = max(0, min(w - 10, x1 + dx))
            ny1 = max(0, min(h - 10, y1 + dy))
            nx2 = max(nx1 + 10, min(w, x2 + dx))
            ny2 = max(ny1 + 10, min(h, y2 + dy))
            interpolated[tid] = (nx1, ny1, nx2, ny2)

        return interpolated, faces, events, poses
