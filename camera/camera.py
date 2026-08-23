import cv2
import threading
import time


class Camera:

    def __init__(self, source, mirror=False):
        self.source = source
        self.mirror = mirror

        self.cap = None
        self.frame = None

        self.running = False

        self.lock = threading.Lock()
        self.thread = None

        # Camera FPS
        self.fps = 0.0
        self.frame_count = 0
        self.start_time = time.time()

    def connect(self):
        while True:

            print("Connecting to camera...")

            if isinstance(self.source, str):
                cap = cv2.VideoCapture(self.source, cv2.CAP_FFMPEG)
            else:
                cap = cv2.VideoCapture(self.source)
            
            cap.set(cv2.CAP_PROP_BUFFERSIZE, 1)

            if cap.isOpened():
                print("Camera connected.")
                self.cap = cap
                return

            print("Connection failed. Retrying in 3 seconds...")
            cap.release()
            time.sleep(3)

    def update(self):
        while self.running:

            if self.cap is None:
                self.connect()

            ret, frame = self.cap.read()
            if ret and self.mirror:
                frame = cv2.flip(frame, 1)

            if not ret:
                print("Frame read failed. Reconnecting...")

                if self.cap is not None:
                    self.cap.release()

                self.cap = None
                time.sleep(1)
                continue

            # Calculate Camera FPS
            self.frame_count += 1
            elapsed = time.time() - self.start_time

            if elapsed >= 1:
                self.fps = self.frame_count / elapsed
                self.frame_count = 0
                self.start_time = time.time()

            with self.lock:
                self.frame = frame.copy()

    def start(self):

        if self.running:
            return

        self.running = True

        self.connect()

        self.thread = threading.Thread(
            target=self.update,
            daemon=True
        )

        self.thread.start()

    def get_frame(self):
        with self.lock:
            if self.frame is None:
                return None

            return self.frame.copy()

    def get_fps(self):
        return self.fps

    def stop(self):

        self.running = False

        if self.thread is not None:
            self.thread.join()

        if self.cap is not None:
            self.cap.release()