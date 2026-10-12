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

logger = logging.getLogger("Surveillance.Camera")


class Camera:
    """Threaded camera frame grabber with auto-reconnect and zero-latency buffering."""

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

    def _connect(self) -> bool:
        try:
            backend = cv2.CAP_FFMPEG if isinstance(self.source, str) else (cv2.CAP_DSHOW if os.name == "nt" else cv2.CAP_ANY)
            cap = cv2.VideoCapture(self.source, backend)
            cap.set(cv2.CAP_PROP_BUFFERSIZE, 1)

            if cap.isOpened():
                with self._lock:
                    if self.cap:
                        self.cap.release()
                    self.cap = cap
                    self.is_connected = True
                logger.info("Camera stream connected successfully.")
                return True

            cap.release()
        except Exception as e:
            logger.warning(f"Connection error: {e}")

        with self._lock:
            self.is_connected = False
        return False

    def _update_loop(self):
        consecutive_failures = 0
        while self.is_running:
            with self._lock:
                cap_ref = self.cap

            if cap_ref is None or not cap_ref.isOpened():
                if not self._connect():
                    time.sleep(self.reconnect_interval)
                    continue
                with self._lock:
                    cap_ref = self.cap

            if cap_ref is None:
                time.sleep(0.05)
                continue

            try:
                ret, frame = cap_ref.read()
            except Exception:
                ret, frame = False, None

            if not ret or frame is None:
                consecutive_failures += 1
                if consecutive_failures >= 30:
                    with self._lock:
                        self.is_connected = False
                        if self.cap:
                            try:
                                self.cap.release()
                            except Exception:
                                pass
                            self.cap = None
                    consecutive_failures = 0
                    time.sleep(0.5)
                else:
                    time.sleep(0.01)
                continue

            consecutive_failures = 0

            if self.mirror:
                frame = cv2.flip(frame, 1)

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
            return self.latest_frame.copy() if self.latest_frame is not None else None

    def set_source(self, new_source: Union[int, str], mirror: bool = False):
        """Switches active video source without restarting worker threads."""
        logger.info(f"Switching video source to: {new_source}")
        with self._lock:
            self.source = new_source
            self.mirror = mirror
            self.latest_frame = None
            self.is_connected = False
            if self.cap:
                try:
                    self.cap.release()
                except Exception:
                    pass
                self.cap = None

    def stop(self):
        """Stops capturing and releases hardware resources."""
        self.is_running = False
        if self._worker_thread and self._worker_thread.is_alive():
            self._worker_thread.join(timeout=1.0)
        if self.cap:
            self.cap.release()
            self.cap = None
        self.is_connected = False
