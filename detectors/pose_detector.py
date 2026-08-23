import time
import mediapipe as mp
from mediapipe.tasks import python
from mediapipe.tasks.python import vision

class PoseDetector:
    def __init__(
        self,
        model_path="models/pose_landmarker_lite.task"
    ):
        base_options = python.BaseOptions(model_asset_path=model_path)
        options = vision.PoseLandmarkerOptions(
            base_options=base_options,
            output_segmentation_masks=False)
        self.detector = vision.PoseLandmarker.create_from_options(options)
        
        self.inference_ms = 0
        self.pose_fps = 0

    def detect_crop(self, crop):
        start = time.perf_counter()
        
        mp_image = mp.Image(image_format=mp.ImageFormat.SRGB, data=crop)
        detection_result = self.detector.detect(mp_image)
        
        self.inference_ms = (time.perf_counter() - start) * 1000
        if self.inference_ms > 0:
            self.pose_fps = 1000 / self.inference_ms
            
        return detection_result

    def get_inference_time(self):
        return self.inference_ms

    def get_detection_fps(self):
        return self.pose_fps