import time

from ultralytics import YOLO


class Detector:

    def __init__(
        self,
        model_path,
        imgsz=320,
        conf=0.3,
        classes=None,
        device="cpu"
    ):

        self.model = YOLO(model_path)

        self.imgsz = imgsz
        self.conf = conf
        self.classes = classes
        self.device = device

        self.inference_ms = 0
        self.detection_fps = 0

    def detect(self, frame):

        start = time.perf_counter()

        results = self.model.predict(
            frame,
            imgsz=self.imgsz,
            conf=self.conf,
            classes=self.classes,
            device=self.device,
            verbose=False
        )

        self.inference_ms = (
            time.perf_counter() - start
        ) * 1000

        if self.inference_ms > 0:
            self.detection_fps = 1000 / self.inference_ms

        return results

    def track(self, frame):

        start = time.perf_counter()

        results = self.model.track(
            frame,
            persist=True,
            tracker="bytetrack.yaml",
            imgsz=self.imgsz,
            conf=self.conf,
            classes=self.classes,
            device=self.device,
            verbose=False
        )

        self.inference_ms = (
            time.perf_counter() - start
        ) * 1000

        if self.inference_ms > 0:
            self.detection_fps = 1000 / self.inference_ms

        return results

    def get_inference_time(self):
        return self.inference_ms

    def get_detection_fps(self):
        return self.detection_fps