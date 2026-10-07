"""
Threaded Camera and RTSP Video Streamer with auto-reconnection and buffering control.
"""

import os
import time
import threading
import logging
from typing import Optional, Union
import cv2
import numpy as np

# Force RTSP to use TCP transport to minimize packet loss and decoding artifacts
os.environ["OPENCV_FFMPEG_CAPTURE_OPTIONS"] = "rtsp_transport;tcp"

logger = logging.getLogger("Surveillance.Camera")


class Camera:
    """
    High-performance threaded camera frame grabber.
    Ensures zero latency by dropping stale buffer frames and auto-reconnecting on signal drops.
    """
    def __init__(self, source: Union[int, str], mirror: bool = False, reconnect_interval: float = 3.0):
        self.source = source
        self.mirror = mirror
        self.reconnect_interval = reconnect_interval

        self.cap: Optional[cv2.VideoCapture] = None
        self.latest_frame: Optional[np.ndarray] = None
        self.is_running: bool = False
        self.is_connected: bool = False

        self._lock = threading.Lock()
        self._worker_thread: Optional[threading.Thread] = None

        # Telemetry
        self.fps: float = 0.0
        self._frame_count: int = 0
        self._fps_timer: float = time.time()

    def _connect(self) -> bool:
        if isinstance(self.source, str):
            cap = cv2.VideoCapture(self.source, cv2.CAP_FFMPEG)
        else:
            # Use DirectShow on Windows for instant webcam connection
            backend = cv2.CAP_DSHOW if os.name == "nt" else cv2.CAP_ANY
            cap = cv2.VideoCapture(self.source, backend)

        cap.set(cv2.CAP_PROP_BUFFERSIZE, 1)

        if cap.isOpened():
            self.cap = cap
            self.is_connected = True
            logger.info("Camera stream connected successfully.")
            return True

        cap.release()
        self.is_connected = False
        logger.warning(f"Failed to connect to camera source. Retrying in {self.reconnect_interval}s...")
        return False

    def _update_loop(self):
        while self.is_running:
            if self.cap is None or not self.cap.isOpened():
                if not self._connect():
                    time.sleep(self.reconnect_interval)
                    continue

            ret, frame = self.cap.read()

            if not ret or frame is None:
                self.is_connected = False
                logger.warning("Frame read dropped. Reconnecting...")
                if self.cap:
                    self.cap.release()
                self.cap = None
                time.sleep(1.0)
                continue

            if self.mirror:
                frame = cv2.flip(frame, 1)

            # Measure source FPS
            self._frame_count += 1
            now = time.time()
            elapsed = now - self._fps_timer
            if elapsed >= 1.0:
                self.fps = self._frame_count / elapsed
                self._frame_count = 0
                self._fps_timer = now

            with self._lock:
                self.latest_frame = frame
                self.is_connected = True

    def start(self):
        """Starts asynchronous frame capture thread."""
        if self.is_running:
            return

        self.is_running = True
        self._connect()
        self._worker_thread = threading.Thread(target=self._update_loop, daemon=True)
        self._worker_thread.start()

    def get_frame(self) -> Optional[np.ndarray]:
        """Retrieves a thread-safe copy of the latest captured frame."""
        with self._lock:
            if self.latest_frame is None:
                return None
            return self.latest_frame.copy()

    def stop(self):
        """Stops capturing and releases hardware resources."""
        self.is_running = False
        if self._worker_thread and self._worker_thread.is_alive():
            self._worker_thread.join(timeout=1.5)

        if self.cap:
            self.cap.release()
            self.cap = None
        self.is_connected = False
