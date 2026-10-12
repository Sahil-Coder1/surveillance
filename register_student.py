"""
Smart Campus - Personnel and Student Enrollment Portal (Web GUI & CLI).
Provides an interactive web window for rapid student onboarding, live camera capture,
photo upload, ArcFace 512-D embedding extraction, and FAISS vector indexing.
"""

import os
import sys
import time
import base64
import glob
import logging
import argparse
import webbrowser
import threading
from typing import Dict, Any

import cv2
import numpy as np
from flask import Flask, render_template, request, jsonify

from config import model_config, storage_config
from detectors.face_detector import FaceDetector
from database.db_manager import DatabaseManager

logging.basicConfig(level=logging.INFO, format="%(asctime)s [%(levelname)s] %(message)s")
logger = logging.getLogger("Surveillance.Register")

# Initialize Flask Application
app = Flask(__name__, template_folder=os.path.join(os.path.dirname(__file__), "templates"))

# Lazy Subsystems (initialized on startup)
face_detector: FaceDetector = None
db_manager: DatabaseManager = None


def get_subsystems():
    global face_detector, db_manager
    if face_detector is None:
        logger.info("Initializing Face Detector and ArcFace vector models...")
        face_detector = FaceDetector(
            model_path=model_config.yunet_model_path,
            conf=model_config.face_confidence
        )
    if db_manager is None:
        db_manager = DatabaseManager(
            uri=storage_config.mongo_uri,
            db_name=storage_config.mongo_db_name
        )
    return face_detector, db_manager


@app.route("/")
def index():
    """Serves the modern enrollment web portal."""
    return render_template("register.html")


@app.route("/api/students", methods=["GET"])
def get_students():
    """Returns all currently enrolled student identities."""
    fd, db = get_subsystems()
    students = db.get_all_students() if db.is_online() else []
    if not students:
        students = fd.faiss_store.metadata
    return jsonify({"students": students})


@app.route("/api/events", methods=["GET"])
def get_events():
    """Returns recent surveillance security anomaly logs."""
    _, db = get_subsystems()
    limit = int(request.args.get("limit", 50))
    return jsonify({"events": db.get_recent_events(limit)})


@app.route("/api/access_logs", methods=["GET"])
def get_access_logs():
    """Returns recent facial recognition verification logs."""
    _, db = get_subsystems()
    limit = int(request.args.get("limit", 50))
    return jsonify({"logs": db.get_recent_access_logs(limit)})


@app.route("/api/register", methods=["POST"])
def register_student_api():
    """Extracts ArcFace embedding from image and registers profile into FAISS."""
    fd, db = get_subsystems()
    data = request.get_json() or {}

    student_id = data.get("student_id", "").strip()
    name = data.get("name", "").strip()
    department = data.get("department", "Campus").strip()
    year = int(data.get("year", 1))
    image_base64 = data.get("image_base64", "")

    if not student_id or not name or not image_base64:
        return jsonify({"success": False, "error": "Missing required fields (ID, name, or photo)."}), 400

    try:
        # Decode base64 image data
        if "," in image_base64:
            image_base64 = image_base64.split(",")[1]
        img_bytes = base64.b64decode(image_base64)
        np_arr = np.frombuffer(img_bytes, np.uint8)
        frame = cv2.imdecode(np_arr, cv2.IMREAD_COLOR)

        if frame is None or frame.size == 0:
            return jsonify({"success": False, "error": "Invalid image format."}), 400

        # Generate 512-D ArcFace facial embedding
        embedding = fd.embedding_generator.generate(frame)
        if embedding is None:
            return jsonify({
                "success": False,
                "error": "No clear face detected in the photo. Please ensure face is well-lit and facing camera."
            }), 400

        # Save photo into known_faces directory for persistent vector bootstrapping
        os.makedirs(storage_config.known_faces_dir, exist_ok=True)
        photo_filename = f"{student_id}_{name.replace(' ', '_')}.jpg"
        photo_path = os.path.join(storage_config.known_faces_dir, photo_filename)
        cv2.imwrite(photo_path, frame)

        # Add vector to FAISS database
        fd.faiss_store.add_embedding(
            embedding=embedding,
            student_id=student_id,
            name=name,
            department=department,
            year=year
        )
        fd.faiss_store.save()

        # Persist profile to MongoDB (with graceful fallback)
        profile = {
            "student_id": student_id,
            "name": name,
            "department": department,
            "year": year,
            "photo_file": photo_filename,
            "enrolled_at": time.strftime("%Y-%m-%d %H:%M:%S")
        }
        db.insert_student(profile)

        logger.info(f"Enrolled student: {name} ({student_id}) into FAISS vector database.")
        return jsonify({
            "success": True,
            "message": f"Successfully enrolled {name} ({student_id})!",
            "total_enrolled": fd.faiss_store.total_faces
        })

    except Exception as e:
        logger.error(f"Enrollment exception: {e}", exc_info=True)
        return jsonify({"success": False, "error": f"Server error: {str(e)}"}), 500


@app.route("/api/delete/<student_id>", methods=["DELETE"])
def delete_student_api(student_id: str):
    """Removes a student and re-synchronizes the FAISS vector index."""
    fd, db = get_subsystems()
    try:
        db.delete_student(student_id)
        # 1. Remove photo from known_faces
        for f in glob.glob(os.path.join(storage_config.known_faces_dir, f"{student_id}_*")):
            try:
                os.remove(f)
            except Exception:
                pass

        # 2. Re-filter metadata and clear index
        initial_meta = list(fd.faiss_store.metadata)
        fd.faiss_store.clear()

        # 3. Re-index remaining faces
        image_paths = glob.glob(os.path.join(storage_config.known_faces_dir, "*"))
        for img_path in image_paths:
            fname = os.path.basename(img_path)
            if not fname.lower().endswith((".png", ".jpg", ".jpeg", ".webp")):
                continue

            base = os.path.splitext(fname)[0]
            sid = base.split("_")[0] if "_" in base else f"STU_{abs(hash(base)) % 100000}"
            sname = base.split("_")[1].replace("_", " ") if "_" in base else base.capitalize()

            img = cv2.imread(img_path)
            if img is not None:
                emb = fd.embedding_generator.generate(img)
                if emb is not None:
                    # Match previous department/year if present
                    prev = next((m for m in initial_meta if m.get("student_id") == sid), {})
                    fd.faiss_store.add_embedding(
                        emb,
                        student_id=sid,
                        name=sname,
                        department=prev.get("department", "Campus"),
                        year=prev.get("year", 1)
                    )

        fd.faiss_store.save()
        return jsonify({"success": True, "message": f"Student {student_id} removed."})

    except Exception as e:
        logger.error(f"Delete student exception: {e}")
        return jsonify({"success": False, "error": str(e)}), 500


# -----------------------------------------------------------------
# Administrative Dashboard & Full Database Management Routes
# -----------------------------------------------------------------
@app.route("/admin")
def admin_page():
    """Serves the full database administrative dashboard."""
    return render_template("admin.html")


@app.route("/api/admin/stats", methods=["GET"])
def get_admin_stats():
    """Returns database telemetry, counts, and category breakdowns."""
    fd, db = get_subsystems()
    stats = db.get_db_stats()
    stats["faiss_total_faces"] = fd.faiss_store.total_faces
    return jsonify(stats)


@app.route("/api/admin/students/<student_id>", methods=["PUT"])
def update_student_api(student_id: str):
    """Updates profile details for an enrolled student and refreshes FAISS metadata."""
    fd, db = get_subsystems()
    data = request.get_json() or {}
    name = data.get("name", "").strip()
    department = data.get("department", "Campus").strip()
    year = int(data.get("year", 1))

    if not name:
        return jsonify({"success": False, "error": "Name cannot be empty."}), 400

    try:
        # 1. Update in MongoDB
        db.update_student(student_id, {"name": name, "department": department, "year": year})

        # 2. Update in FAISS Store metadata
        updated_faiss = False
        for m in fd.faiss_store.metadata:
            if m.get("student_id") == student_id:
                m["name"] = name
                m["department"] = department
                m["year"] = year
                updated_faiss = True

        if updated_faiss:
            fd.faiss_store.save()

        return jsonify({"success": True, "message": f"Updated profile for {name} ({student_id})."})
    except Exception as e:
        logger.error(f"Error updating student {student_id}: {e}")
        return jsonify({"success": False, "error": str(e)}), 500


@app.route("/api/admin/events/<event_id>", methods=["DELETE"])
def delete_event_api(event_id: str):
    """Deletes a specific security anomaly event record."""
    _, db = get_subsystems()
    success = db.delete_event(event_id)
    return jsonify({"success": success})


@app.route("/api/admin/events/clear", methods=["POST"])
def clear_events_api():
    """Purges security events (optionally filtered by type)."""
    _, db = get_subsystems()
    data = request.get_json() or {}
    event_type = data.get("event_type")
    count = db.clear_events(event_type=event_type)
    return jsonify({"success": True, "deleted_count": count})


@app.route("/api/admin/access_logs/<log_id>", methods=["DELETE"])
def delete_access_log_api(log_id: str):
    """Deletes a specific face access audit log entry."""
    _, db = get_subsystems()
    success = db.delete_access_log(log_id)
    return jsonify({"success": success})


@app.route("/api/admin/access_logs/clear", methods=["POST"])
def clear_access_logs_api():
    """Purges facial access verification logs."""
    _, db = get_subsystems()
    count = db.clear_access_logs()
    return jsonify({"success": True, "deleted_count": count})


@app.route("/api/admin/resync", methods=["POST"])
def resync_database_api():
    """Resynchronizes FAISS vectors and metadata from MongoDB."""
    fd, db = get_subsystems()
    try:
        fd.faiss_store.sync_from_mongodb(storage_config.mongo_uri, storage_config.mongo_db_name)
        return jsonify({"success": True, "total_faces": fd.faiss_store.total_faces})
    except Exception as e:
        return jsonify({"success": False, "error": str(e)}), 500


def run_web_server(port: int = 5000):
    """Launches the enrollment web server and automatically opens browser window."""
    # Pre-initialize AI models
    get_subsystems()

    url = f"http://127.0.0.1:{port}"
    logger.info("=" * 60)
    logger.info(f"🚀 Student Face Enrollment Web Portal active at: {url}")
    logger.info("=" * 60)

    # Open browser window after brief startup delay
    def open_browser():
        time.sleep(1.2)
        webbrowser.open(url)

    threading.Thread(target=open_browser, daemon=True).start()
    app.run(host="127.0.0.1", port=port, debug=False, use_reloader=False)


def run_cli_fallback():
    """Terminal CLI fallback for headless or script usage."""
    print("=" * 60)
    print("      Smart Campus Surveillance - Student Enrollment (CLI)      ")
    print("=" * 60)

    student_id = input("Enter Student ID: ").strip()
    name = input("Enter Full Name: ").strip()
    department = input("Enter Department: ").strip() or "Campus"
    year = int(input("Enter Academic Year (1-4): ").strip() or "1")
    img_path = input("Enter Path to Face Photo: ").strip().strip('"')

    if not os.path.exists(img_path):
        print(f"Error: Photo '{img_path}' not found.")
        return

    img = cv2.imread(img_path)
    if img is None:
        print("Error: Invalid image.")
        return

    fd, db = get_subsystems()
    emb = fd.embedding_generator.generate(img)
    if emb is None:
        print("Error: No face detected in photo.")
        return

    os.makedirs(storage_config.known_faces_dir, exist_ok=True)
    dst = os.path.join(storage_config.known_faces_dir, f"{student_id}_{name.replace(' ', '_')}.jpg")
    cv2.imwrite(dst, img)

    fd.faiss_store.add_embedding(emb, student_id=student_id, name=name, department=department, year=year)
    fd.faiss_store.save()
    print(f"Successfully registered {name} ({student_id}) into FAISS vector index!")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Student Face Enrollment Portal")
    parser.add_argument("--cli", action="store_true", help="Run in terminal CLI mode instead of Web GUI")
    parser.add_argument("--port", type=int, default=5000, help="Web portal port (default: 5000)")
    args = parser.parse_args()

    if args.cli:
        run_cli_fallback()
    else:
        run_web_server(port=args.port)
