import time
import cv2
import os
import glob
import numpy as np
from recognition.recognizer import Recognizer
from config import FAISS_INDEX_PATH, FAISS_METADATA_PATH, RECOGNITION_THRESHOLD


class FaceDetector:

    def __init__(
        self,
        model_path,
        imgsz=320,
        conf=0.4
    ):
        self.imgsz = imgsz
        self.conf = conf

        # Initialize YuNet
        self.detector = cv2.FaceDetectorYN.create(
            model=model_path,
            config="",
            input_size=(imgsz, imgsz),
            score_threshold=conf,
            nms_threshold=0.3,
            top_k=5000
        )

        print("Loading Face Recognition Model (InsightFace ArcFace + FAISS)...")
        self.recognizer = Recognizer(
            faiss_path=FAISS_INDEX_PATH,
            metadata_path=FAISS_METADATA_PATH,
            threshold=RECOGNITION_THRESHOLD
        )

        self.known_faces_dir = "known_faces"
        os.makedirs(self.known_faces_dir, exist_ok=True)

        self.inference_ms = 0
        self.face_fps = 0

        self.load_known_faces()

    def load_known_faces(self):
        if self.recognizer.faiss.total_faces() > 0:
            print(f"FAISS database loaded. Total registered faces: {self.recognizer.faiss.total_faces()}")
            return

        print("FAISS database is empty. Scanning 'known_faces' directory to bootstrap...")
        image_paths = glob.glob(os.path.join(self.known_faces_dir, "*"))
        count = 0
        for img_path in image_paths:
            filename = os.path.basename(img_path)
            if not filename.lower().endswith(('.png', '.jpg', '.jpeg', '.webp')):
                continue
            
            raw_name = os.path.splitext(filename)[0]
            base_name = raw_name.split('_')[0].split('-')[0]
            name = ''.join([c for c in base_name if not c.isdigit()]).strip().capitalize()

            img = cv2.imread(img_path)
            if img is None:
                continue

            h, w = img.shape[:2]
            self.detector.setInputSize((w, h))
            ret, faces = self.detector.detect(img)

            if faces is not None and len(faces) > 0:
                embedding = self.recognizer.embedding_generator.generate(img)
                if embedding is not None:
                    student_id = f"STU_{abs(hash(name)) % 100000:05d}"
                    self.recognizer.faiss.add_embedding(
                        embedding,
                        student_id=student_id,
                        name=name,
                        department="N/A",
                        year=0
                    )
                    count += 1
                    print(f"Bootstrapped face reference for: {name} (from '{filename}')")
            else:
                print(f"Warning: Could not detect face in reference image '{filename}'")

        if count > 0:
            self.recognizer.faiss.save()
            print(f"FAISS database bootstrapped and saved. Total registered faces: {self.recognizer.faiss.total_faces()}")
        else:
            print("No reference faces were registered during bootstrap.")

    def get_embedding(self, face_img):
        return self.recognizer.embedding_generator.generate(face_img)

    def detect(self, frame):
        start = time.perf_counter()
        
        h, w = frame.shape[:2]
        self.detector.setInputSize((w, h))
        ret, faces = self.detector.detect(frame)

        self.inference_ms = (time.perf_counter() - start) * 1000
        if self.inference_ms > 0:
            self.face_fps = 1000 / self.inference_ms

        return faces

    def recognize_face(self, frame, bbox):
        x1, y1, x2, y2 = bbox
        h, w = frame.shape[:2]
        box_w = x2 - x1
        box_h = y2 - y1
        pad_x = int(box_w * 0.3)
        pad_y = int(box_h * 0.3)

        px1 = max(0, x1 - pad_x)
        py1 = max(0, y1 - pad_y)
        px2 = min(w, x2 + pad_x)
        py2 = min(h, y2 + pad_y)

        face_crop = frame[py1:py2, px1:px2]
        if face_crop.size > 0:
            result = self.recognizer.recognize(face_crop)
            if result is not None:
                return result["name"], int(result["similarity"] * 100)
        return "Unknown", 0

    def get_inference_time(self):
        return self.inference_ms

    def get_face_fps(self):
        return self.face_fps