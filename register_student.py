import os
import shutil
import time
import cv2
import warnings

# Suppress internal scikit-image warnings from InsightFace
warnings.filterwarnings("ignore", category=FutureWarning, module="insightface")

from config import CAMERA_SOURCE, FACE_MODEL_PATH
from detectors.face_detector import FaceDetector
from database.db_manager import DatabaseManager
from camera.camera import Camera


def main():
    print("==================================================")
    print("       Smart Campus Student Registration          ")
    print("==================================================")

    # 1. Get Student Information
    while True:
        student_id = input("Enter Student ID (e.g. STU1001): ").strip()
        if student_id:
            break
        print("Student ID cannot be empty.")

    while True:
        name = input("Enter Student Name: ").strip()
        if name:
            break
        print("Name cannot be empty.")

    while True:
        department = input("Enter Department (e.g. CSE): ").strip()
        if department:
            break
        print("Department cannot be empty.")

    while True:
        year_str = input("Enter Academic Year (1-4): ").strip()
        try:
            year = int(year_str)
            if 1 <= year <= 4:
                break
            print("Year must be between 1 and 4.")
        except ValueError:
            print("Please enter a valid integer year.")

    # 2. Setup Directories
    temp_dir = os.path.join("data", "faces", student_id)
    os.makedirs(temp_dir, exist_ok=True)

    # 3. Initialize Models and Database
    print("\nInitializing Face Detection and Recognition engine...")
    face_detector = FaceDetector(model_path=FACE_MODEL_PATH)
    db_manager = DatabaseManager()

    # 4. Open Camera Source
    print("\nConnecting to camera...")
    camera = Camera(CAMERA_SOURCE)
    camera.start()

    cv2.namedWindow("Register Student", cv2.WINDOW_NORMAL)
    cv2.resizeWindow("Register Student", 800, 600)

    print("\nPosition yourself in front of the camera.")
    print("Capturing 25 face samples. Tilt/rotate head slightly for better accuracy.")
    print("Press 'q' to cancel registration.")

    capture_count = 0
    target_captures = 25
    last_capture_time = 0
    capture_interval = 0.3  # seconds between captures to get diverse angles

    try:
        while capture_count < target_captures:
            frame = camera.get_frame()
            if frame is None:
                time.sleep(0.01)
                continue

            display_frame = frame.copy()
            results = face_detector.detect(frame)

            face_box = None
            if results and len(results[0].boxes) > 0:
                # Take the largest/first face box detected
                box = results[0].boxes[0]
                x1, y1, x2, y2 = map(int, box.xyxy[0])
                face_box = (x1, y1, x2, y2)
                
                # Draw bounding box and guides on display
                cv2.rectangle(display_frame, (x1, y1), (x2, y2), (0, 255, 0), 2)

                # Capture logic
                now = time.time()
                if now - last_capture_time >= capture_interval:
                    capture_count += 1
                    
                    # We save the full image frame (so we can generate embeddings with full context later)
                    img_path = os.path.join(temp_dir, f"{student_id}_{capture_count}.jpg")
                    cv2.imwrite(img_path, frame)
                    
                    last_capture_time = now
                    print(f"Captured sample {capture_count}/{target_captures}")

            # HUD text
            status_text = f"Captured: {capture_count}/{target_captures}"
            cv2.putText(
                display_frame,
                status_text,
                (20, 40),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.8,
                (0, 255, 255),
                2,
                cv2.LINE_AA
            )
            cv2.putText(
                display_frame,
                "Tilt/turn head slightly. 'q' to abort.",
                (20, 80),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.6,
                (220, 220, 220),
                1,
                cv2.LINE_AA
            )

            cv2.imshow("Register Student", display_frame)
            if cv2.waitKey(1) & 0xFF == ord("q"):
                print("Registration aborted by user.")
                shutil.rmtree(temp_dir)
                camera.stop()
                cv2.destroyAllWindows()
                return

    except Exception as e:
        print(f"Error during capture: {e}")
        shutil.rmtree(temp_dir)
        camera.stop()
        cv2.destroyAllWindows()
        return

    # 5. Clean up camera capture window
    camera.stop()
    cv2.destroyAllWindows()

    print("\nFace capture complete. Generating embeddings...")

    # 6. Generate and Save Embeddings to FAISS
    registered_count = 0
    image_names = os.listdir(temp_dir)

    for img_name in image_names:
        img_path = os.path.join(temp_dir, img_name)
        img = cv2.imread(img_path)
        if img is None:
            continue

        # Get embedding of the full reference image
        embedding = face_detector.get_embedding(img)
        if embedding is not None:
            face_detector.recognizer.faiss.add_embedding(
                embedding,
                student_id=student_id,
                name=name,
                department=department,
                year=year
            )
            registered_count += 1

    if registered_count > 0:
        # Save FAISS index
        face_detector.recognizer.faiss.save()
        print(f"Successfully generated and stored {registered_count} embeddings in FAISS index.")

        # 7. Save Student Profile in MongoDB
        student_profile = {
            "student_id": student_id,
            "name": name,
            "department": department,
            "year": year,
            "embedding_count": registered_count,
            "registered_at": time.strftime("%Y-%m-%d %H:%M:%S")
        }
        db_manager.insert_student(student_profile)
        print("Registration complete!")
    else:
        print("Failed to register student. No face embeddings could be generated from the captured samples.")

    # 8. Clean up temp images
    try:
        shutil.rmtree(temp_dir)
        # Also clean up parent directories if empty
        parent_dir = os.path.dirname(temp_dir)
        if len(os.listdir(parent_dir)) == 0:
            os.rmdir(parent_dir)
    except Exception as e:
        print(f"Failed to cleanup temp files: {e}")


if __name__ == "__main__":
    main()
