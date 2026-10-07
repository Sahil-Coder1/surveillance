"""
Smart Campus - Personnel and Student Enrollment Utility.
Enrolls face embeddings into the FAISS vector database and records metadata in MongoDB.
"""

import os
import shutil
import time
import logging
import cv2

from config import camera_config, model_config, storage_config
from core.camera import Camera
from detectors.face_detector import FaceDetector
from database.db_manager import DatabaseManager

logging.basicConfig(level=logging.INFO, format="%(asctime)s [%(levelname)s] %(message)s")
logger = logging.getLogger("Surveillance.Register")


def prompt_non_empty(prompt_text: str) -> str:
    while True:
        val = input(prompt_text).strip()
        if val:
            return val
        print("Value cannot be empty.")


def prompt_year() -> int:
    while True:
        year_str = input("Enter Academic Year (1-4): ").strip()
        try:
            year = int(year_str)
            if 1 <= year <= 4:
                return year
            print("Year must be between 1 and 4.")
        except ValueError:
            print("Please enter a valid integer.")


def main():
    print("=" * 60)
    print("      Smart Campus Surveillance - Student Enrollment       ")
    print("=" * 60)

    student_id = prompt_non_empty("Enter Student / Staff ID (e.g. STU1001): ")
    name = prompt_non_empty("Enter Full Name: ")
    department = prompt_non_empty("Enter Department (e.g. CSE): ")
    year = prompt_year()

    temp_dir = os.path.join(storage_config.known_faces_dir, f"temp_{student_id}")
    os.makedirs(temp_dir, exist_ok=True)

    print("\nInitializing Face Detection and Database Subsystems...")
    face_detector = FaceDetector(
        model_path=model_config.yunet_model_path,
        conf=model_config.face_confidence
    )
    db_manager = DatabaseManager(
        uri=storage_config.mongo_uri,
        db_name=storage_config.mongo_db_name
    )

    print("\nConnecting to camera...")
    camera = Camera(source=camera_config.source, mirror=camera_config.use_webcam)
    camera.start()

    window_name = "Student Face Enrollment"
    cv2.namedWindow(window_name, cv2.WINDOW_NORMAL)
    cv2.resizeWindow(window_name, 800, 600)

    print("\nPosition yourself directly in front of the camera.")
    print("Capturing 20 face samples. Tilt/turn head slightly for maximum vector diversity.")
    print("Press 'q' to cancel registration.\n")

    capture_count = 0
    target_captures = 20
    last_capture_time = 0.0
    capture_interval = 0.25

    try:
        while capture_count < target_captures:
            frame = camera.get_frame()
            if frame is None:
                time.sleep(0.01)
                continue

            display_frame = frame.copy()
            faces = face_detector.detect(frame)

            if faces is not None and len(faces) > 0:
                # Highlight largest detected face
                face = max(faces, key=lambda f: f[2] * f[3])
                x, y, w, h = map(int, face[0:4])
                cv2.rectangle(display_frame, (x, y), (x + w, y + h), (0, 255, 0), 2)

                now = time.time()
                if now - last_capture_time >= capture_interval:
                    capture_count += 1
                    img_path = os.path.join(temp_dir, f"{student_id}_{capture_count}.jpg")
                    cv2.imwrite(img_path, frame)
                    last_capture_time = now
                    print(f"Captured sample {capture_count}/{target_captures}")

            # HUD Display
            status_text = f"Captured: {capture_count}/{target_captures}"
            cv2.putText(display_frame, status_text, (20, 40), cv2.FONT_HERSHEY_SIMPLEX, 0.8, (0, 255, 255), 2, cv2.LINE_AA)
            cv2.putText(display_frame, "Tilt head slightly. Press 'q' to abort.", (20, 75), cv2.FONT_HERSHEY_SIMPLEX, 0.55, (200, 200, 200), 1, cv2.LINE_AA)

            cv2.imshow(window_name, display_frame)
            if cv2.waitKey(1) & 0xFF == ord("q"):
                print("Registration aborted by user.")
                shutil.rmtree(temp_dir, ignore_errors=True)
                camera.stop()
                cv2.destroyAllWindows()
                return

    except Exception as e:
        logger.error(f"Error during video capture: {e}")
        shutil.rmtree(temp_dir, ignore_errors=True)
        camera.stop()
        cv2.destroyAllWindows()
        return

    camera.stop()
    cv2.destroyAllWindows()

    print("\nProcessing captured facial samples into 512-D embeddings...")
    registered_count = 0
    image_names = os.listdir(temp_dir)

    for img_name in image_names:
        img_path = os.path.join(temp_dir, img_name)
        img = cv2.imread(img_path)
        if img is None:
            continue

        embedding = face_detector.embedding_generator.generate(img)
        if embedding is not None:
            face_detector.faiss_store.add_embedding(
                embedding,
                student_id=student_id,
                name=name,
                department=department,
                year=year
            )
            registered_count += 1

    if registered_count > 0:
        face_detector.faiss_store.save()
        print(f"Successfully added {registered_count} embeddings to FAISS vector index.")

        # Persist student profile
        profile = {
            "student_id": student_id,
            "name": name,
            "department": department,
            "year": year,
            "embeddings_count": registered_count,
            "enrolled_at": time.strftime("%Y-%m-%d %H:%M:%S")
        }
        db_manager.insert_student(profile)
        print(f"Enrollment completed successfully for {name} ({student_id})!")
    else:
        print("Failed to register: No valid face embeddings could be generated.")

    shutil.rmtree(temp_dir, ignore_errors=True)


if __name__ == "__main__":
    main()
