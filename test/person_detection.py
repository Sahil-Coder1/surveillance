import os
import time
import threading
import datetime
import numpy as np

# Force RTSP to use TCP to avoid UDP packet loss and HEVC (H.265) POC errors
os.environ["OPENCV_FFMPEG_CAPTURE_OPTIONS"] = "rtsp_transport;tcp"

import cv2
from ultralytics import YOLO

# ==========================
# Configuration
# ==========================
WINDOW_NAME = "Smart Campus Surveillance"
WINDOW_WIDTH = 1280
WINDOW_HEIGHT = 720

# Load YOLOv8 Nano model
model = YOLO("yolov8s.pt")

username = "admin"
password = "123456"

rtsp_url = (
    f"rtsp://{username}:{password}"
    "@192.168.1.4:5543/"
    "a66abb5684c45962d887564f08346e8d/live/channel0"
)

class VideoStream:
    def __init__(self, url):
        self.url = url
        self.cap = cv2.VideoCapture(url, cv2.CAP_FFMPEG)
        self.cap.set(cv2.CAP_PROP_BUFFERSIZE, 1)
        self.ret = False
        self.frame = None
        self.running = True
        self.lock = threading.Lock()
        self.failed_reads = 0
        self.online = self.cap.isOpened()
        
        # Start background thread even if isOpened is initially False,
        # so it will attempt reconnection.
        self.thread = threading.Thread(target=self._update, daemon=True)
        self.thread.start()

    def _update(self):
        while self.running:
            ret, frame = self.cap.read()
            with self.lock:
                if ret:
                    self.frame = frame
                    self.ret = True
                    self.failed_reads = 0
                    self.online = True
                else:
                    self.ret = False
                    self.failed_reads += 1
                    print("Frame dropped...")
                    if self.failed_reads >= 10:
                        self.online = False
                        print("10 consecutive failed reads. Reconnecting...")
                        self.cap.release()
                        time.sleep(1)
                        self.cap = cv2.VideoCapture(self.url, cv2.CAP_FFMPEG)
                        self.cap.set(cv2.CAP_PROP_BUFFERSIZE, 1)
                        self.failed_reads = 0
            if not ret:
                time.sleep(0.01)

    def read(self):
        with self.lock:
            return self.ret, self.frame, self.online

    def release(self):
        self.running = False
        self.thread.join(timeout=1.0)
        self.cap.release()

# ==========================
# Open Camera
# ==========================
cap = VideoStream(rtsp_url)

cv2.namedWindow(WINDOW_NAME, cv2.WINDOW_NORMAL)
cv2.resizeWindow(WINDOW_NAME, WINDOW_WIDTH, WINDOW_HEIGHT)

frame_count = 0
results = []
person_count = 0

# FPS calculation variables
fps_accum = 0
fps_start_time = time.perf_counter()
fps_display = 0.0

while True:
    # Calculate processing FPS
    fps_accum += 1
    now = time.perf_counter()
    if now - fps_start_time >= 1.0:
        fps_display = fps_accum / (now - fps_start_time)
        fps_accum = 0
        fps_start_time = now

    # Read frame (always grabs the latest decoded frame from the background thread)
    ret, frame, online = cap.read()

    if online and (not ret or frame is None):
        time.sleep(0.005)
        continue

    # If offline, generate a black frame placeholder for HUD rendering
    if not online:
        frame = np.zeros((720, 1280, 3), dtype=np.uint8)
        person_count = 0
    else:
        frame_count += 1

        # Resize for AI
        ai_frame = cv2.resize(frame, (320, 320))

        # Run YOLO every 3rd frame
        if frame_count % 3 == 0:
            results = model.track(
                ai_frame,
                persist=True,
                tracker="bytetrack.yaml",
                classes=[0],
                conf=0.30,
                imgsz=640,
                verbose=False,
            )

        scale_x = frame.shape[1] / 320
        scale_y = frame.shape[0] / 320

        person_count = 0

        for result in results:
            for box in result.boxes:
                person_count += 1

                x1, y1, x2, y2 = map(int, box.xyxy[0])

                x1 = int(x1 * scale_x)
                y1 = int(y1 * scale_y)
                x2 = int(x2 * scale_x)
                y2 = int(y2 * scale_y)

                confidence = float(box.conf[0])

                # Get tracking ID if available
                if box.id is not None:
                    track_id = int(box.id[0])
                    label = f"Person #{track_id} ({int(confidence * 100)}%)"
                else:
                    label = f"Person ({int(confidence * 100)}%)"

                cv2.rectangle(frame, (x1, y1), (x2, y2), (0, 255, 0), 2)

                cv2.putText(
                    frame,
                    label,
                    (x1, y1 - 10),
                    cv2.FONT_HERSHEY_SIMPLEX,
                    0.6,
                    (0, 255, 0),
                    2,
                    cv2.LINE_AA,
                )

    # Resize to standardized window size for display
    display = cv2.resize(frame, (WINDOW_WIDTH, WINDOW_HEIGHT))

    # ==========================
    # Draw Premium HUD
    # ==========================
    # 1. Dark semi-transparent header bar
    overlay = display.copy()
    cv2.rectangle(overlay, (0, 0), (WINDOW_WIDTH, 50), (15, 15, 15), -1)
    cv2.addWeighted(overlay, 0.7, display, 0.3, 0, display)

    # 2. Camera Status indicator (Online/Offline)
    status_text = "CAMERA: ONLINE" if online else "CAMERA: OFFLINE"
    status_color = (0, 255, 0) if online else (0, 0, 255)
    # Draw status indicator dot
    cv2.circle(display, (30, 25), 8, status_color, -1)
    cv2.putText(
        display,
        status_text,
        (50, 32),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.6,
        status_color,
        2,
        cv2.LINE_AA
    )

    # 3. FPS Counter
    cv2.putText(
        display,
        f"FPS: {fps_display:.1f}",
        (350, 32),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.6,
        (255, 255, 255),
        2,
        cv2.LINE_AA
    )

    # 4. People Count Overlay
    if online:
        cv2.putText(
            display,
            f"PEOPLE DETECTED: {person_count}",
            (550, 32),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.6,
            (0, 255, 255),
            2,
            cv2.LINE_AA
        )
    else:
        # If offline, display a large warning in the center of the screen
        cv2.putText(
            display,
            "CAMERA CONNECTION LOST",
            (WINDOW_WIDTH // 2 - 270, WINDOW_HEIGHT // 2 - 20),
            cv2.FONT_HERSHEY_SIMPLEX,
            1.1,
            (0, 0, 255),
            3,
            cv2.LINE_AA
        )
        cv2.putText(
            display,
            "Attempting to reconnect...",
            (WINDOW_WIDTH // 2 - 160, WINDOW_HEIGHT // 2 + 30),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.7,
            (200, 200, 200),
            2,
            cv2.LINE_AA
        )

    # 5. Timestamp overlay
    timestamp_str = datetime.datetime.now().strftime("%Y-%m-%d %H:%M:%S")
    cv2.putText(
        display,
        timestamp_str,
        (980, 32),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.6,
        (220, 220, 220),
        2,
        cv2.LINE_AA
    )

    cv2.imshow(WINDOW_NAME, display)

    if cv2.waitKey(1) & 0xFF == ord("q"):
        break

cap.release()
cv2.destroyAllWindows()