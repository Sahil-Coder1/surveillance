"""
MongoDB Database Manager with Asynchronous User and Event Logging.
Provides persistent storage for student profiles, access logs, and real-time security events.
"""

import time
import base64
import logging
from concurrent.futures import ThreadPoolExecutor
from typing import Dict, Any, Optional, List, Tuple
import cv2
import numpy as np
import pymongo
from bson import ObjectId

logger = logging.getLogger("Surveillance.Database")


def frame_to_base64_snapshot(
    frame: Optional[np.ndarray],
    bbox: Optional[Tuple[int, int, int, int]] = None,
    max_dim: int = 640
) -> Optional[str]:
    """Encodes a video frame into a lightweight base64 JPEG snapshot string."""
    if frame is None or frame.size == 0:
        return None
    try:
        h, w = frame.shape[:2]
        if w > max_dim or h > max_dim:
            scale = max_dim / max(w, h)
            thumb = cv2.resize(frame, (int(w * scale), int(h * scale)), interpolation=cv2.INTER_AREA)
        else:
            scale = 1.0
            thumb = frame.copy()

        if bbox is not None:
            bx1, by1, bx2, by2 = bbox
            cv2.rectangle(
                thumb,
                (int(bx1 * scale), int(by1 * scale)),
                (int(bx2 * scale), int(by2 * scale)),
                (0, 0, 255),
                2
            )

        success, buf = cv2.imencode(".jpg", thumb, [cv2.IMWRITE_JPEG_QUALITY, 70])
        if success:
            encoded = base64.b64encode(buf).decode("utf-8")
            return f"data:image/jpeg;base64,{encoded}"
    except Exception as e:
        logger.debug(f"Snapshot base64 encoding error: {e}")
    return None


class DatabaseManager:
    """
    Manages MongoDB persistence for student records, facial access logs, and surveillance events.
    Operates with non-blocking async execution and graceful offline fallback.
    """

    def __init__(self, uri: str = "mongodb://localhost:27017", db_name: str = "campus_surveillance"):
        self.uri = uri
        self.db_name = db_name
        self.client: Optional[pymongo.MongoClient] = None
        self.db: Optional[Any] = None
        self.online: bool = False
        self._executor = ThreadPoolExecutor(max_workers=2, thread_name_prefix="MongoDBWorker")

        self.connect()

    def connect(self) -> bool:
        """Attempts connection to MongoDB instance with a short timeout."""
        try:
            self.client = pymongo.MongoClient(self.uri, serverSelectionTimeoutMS=2000)
            self.client.server_info()
            self.db = self.client[self.db_name]
            self.online = True

            # Ensure indexes on critical query fields
            self.db["students"].create_index("student_id", unique=True)
            self.db["access_logs"].create_index([("timestamp", -1)])
            self.db["security_events"].create_index([("timestamp", -1)])

            logger.info("MongoDB database connection established and indexes verified.")
            return True
        except Exception as e:
            logger.warning(f"MongoDB not reachable ({e}). Running in offline/local storage mode.")
            self.client = None
            self.db = None
            self.online = False
            return False

    def is_online(self) -> bool:
        """Verifies if database server is reachable."""
        if not self.online:
            return self.connect()
        try:
            self.client.server_info()
            return True
        except Exception:
            self.online = False
            return False

    # -------------------------------------------------------------
    # Student / Personnel Profile Management
    # -------------------------------------------------------------
    def insert_student(self, student_data: Dict[str, Any]) -> bool:
        """Upserts a student profile record."""
        if not self.is_online():
            logger.debug("MongoDB offline: skipping database record write.")
            return False

        try:
            col = self.db["students"]
            col.update_one(
                {"student_id": student_data["student_id"]},
                {"$set": student_data},
                upsert=True
            )
            logger.info(f"Upserted profile for student: {student_data.get('name')} ({student_data.get('student_id')})")
            return True
        except Exception as e:
            logger.error(f"Failed to upsert student record: {e}")
            return False

    def get_student(self, student_id: str) -> Optional[Dict[str, Any]]:
        """Retrieves a student profile by student ID."""
        if not self.is_online():
            return None

        try:
            doc = self.db["students"].find_one({"student_id": student_id})
            if doc and "_id" in doc:
                doc["_id"] = str(doc["_id"])
            return doc
        except Exception as e:
            logger.error(f"Failed to query student profile: {e}")
            return None

    def get_all_students(self) -> List[Dict[str, Any]]:
        """Returns all enrolled student records."""
        if not self.is_online():
            return []

        try:
            cursor = self.db["students"].find({}).sort("name", 1)
            results = []
            for doc in cursor:
                doc["_id"] = str(doc["_id"])
                results.append(doc)
            return results
        except Exception as e:
            logger.error(f"Failed to retrieve students: {e}")
            return []

    def delete_student(self, student_id: str) -> bool:
        """Deletes a student record by student ID."""
        if not self.is_online():
            return False

        try:
            res = self.db["students"].delete_one({"student_id": student_id})
            return res.deleted_count > 0
        except Exception as e:
            logger.error(f"Failed to delete student: {e}")
            return False

    def update_student(self, student_id: str, updates: Dict[str, Any]) -> bool:
        """Updates fields of a registered student profile."""
        if not self.is_online():
            return False
        try:
            clean_updates = {k: v for k, v in updates.items() if k not in ("_id", "student_id")}
            clean_updates["updated_at"] = time.time()
            res = self.db["students"].update_one(
                {"student_id": student_id},
                {"$set": clean_updates}
            )
            return res.matched_count > 0
        except Exception as e:
            logger.error(f"Failed to update student {student_id}: {e}")
            return False

    # -------------------------------------------------------------
    # Event & Access Logging (Asynchronous & Non-Blocking)
    # -------------------------------------------------------------
    def log_access(
        self,
        student_id: str,
        name: str,
        confidence_pct: int,
        camera_source: str = "Live Camera",
        frame: Optional[np.ndarray] = None,
        bbox: Optional[Tuple[int, int, int, int]] = None
    ):
        """Asynchronously records a recognized identity access event with face snapshot."""
        if not self.online:
            return

        frame_copy = frame.copy() if frame is not None else None

        def _task():
            try:
                face_crop = None
                if frame_copy is not None and bbox is not None:
                    x1, y1, x2, y2 = bbox
                    pad = 20
                    h, w = frame_copy.shape[:2]
                    face_crop = frame_copy[max(0, y1 - pad):min(h, y2 + pad), max(0, x1 - pad):min(w, x2 + pad)]

                target = face_crop if (face_crop is not None and face_crop.size > 0) else frame_copy
                snapshot_b64 = frame_to_base64_snapshot(target, max_dim=240)

                record = {
                    "event_type": "FACE_RECOGNIZED",
                    "student_id": student_id,
                    "name": name,
                    "confidence_pct": confidence_pct,
                    "camera_source": camera_source,
                    "snapshot": snapshot_b64,
                    "timestamp": time.time(),
                    "datetime_str": time.strftime("%Y-%m-%d %H:%M:%S")
                }
                self.db["access_logs"].insert_one(record)
            except Exception as e:
                logger.debug(f"Access log write exception: {e}")

        self._executor.submit(_task)

    def log_event(
        self,
        event_type: str,
        track_id: Any = "N/A",
        confidence: float = 0.0,
        camera_source: str = "Live Camera",
        details: Dict[str, Any] = None,
        frame: Optional[np.ndarray] = None,
        bbox: Optional[Tuple[int, int, int, int]] = None
    ):
        """Asynchronously records a security alert or activity anomaly with base64 snapshot."""
        if not self.online:
            return

        frame_copy = frame.copy() if frame is not None else None

        def _task():
            try:
                snapshot_b64 = frame_to_base64_snapshot(frame_copy, bbox=bbox, max_dim=640)
                record = {
                    "event_type": event_type,
                    "track_id": str(track_id),
                    "confidence": float(confidence),
                    "camera_source": camera_source,
                    "details": details or {},
                    "snapshot": snapshot_b64,
                    "timestamp": time.time(),
                    "datetime_str": time.strftime("%Y-%m-%d %H:%M:%S")
                }
                self.db["security_events"].insert_one(record)
            except Exception as e:
                logger.debug(f"Event log write exception: {e}")

        self._executor.submit(_task)

    def get_recent_events(self, limit: int = 50) -> List[Dict[str, Any]]:
        """Retrieves recent security anomaly logs."""
        if not self.is_online():
            return []

        try:
            cursor = self.db["security_events"].find({}).sort("timestamp", -1).limit(limit)
            results = []
            for doc in cursor:
                doc["_id"] = str(doc["_id"])
                results.append(doc)
            return results
        except Exception as e:
            logger.error(f"Failed to query security events: {e}")
            return []

    def get_recent_access_logs(self, limit: int = 50) -> List[Dict[str, Any]]:
        """Retrieves recent facial recognition access logs."""
        if not self.is_online():
            return []

        try:
            cursor = self.db["access_logs"].find({}).sort("timestamp", -1).limit(limit)
            results = []
            for doc in cursor:
                doc["_id"] = str(doc["_id"])
                results.append(doc)
            return results
        except Exception as e:
            logger.error(f"Failed to query access logs: {e}")
            return []

    # -------------------------------------------------------------
    # Administrative & Database Maintenance Operations
    # -------------------------------------------------------------
    def delete_event(self, event_id: str) -> bool:
        """Deletes a single security event record by ID."""
        if not self.is_online():
            return False
        try:
            oid = ObjectId(event_id) if ObjectId.is_valid(event_id) else event_id
            res = self.db["security_events"].delete_one({"_id": oid})
            return res.deleted_count > 0
        except Exception as e:
            logger.error(f"Failed to delete event {event_id}: {e}")
            return False

    def clear_events(self, event_type: Optional[str] = None) -> int:
        """Clears events matching type filter, or clears all events if None."""
        if not self.is_online():
            return 0
        try:
            query = {"event_type": event_type} if event_type else {}
            res = self.db["security_events"].delete_many(query)
            return res.deleted_count
        except Exception as e:
            logger.error(f"Failed to clear events: {e}")
            return 0

    def delete_access_log(self, log_id: str) -> bool:
        """Deletes a single access log entry by ID."""
        if not self.is_online():
            return False
        try:
            oid = ObjectId(log_id) if ObjectId.is_valid(log_id) else log_id
            res = self.db["access_logs"].delete_one({"_id": oid})
            return res.deleted_count > 0
        except Exception as e:
            logger.error(f"Failed to delete access log {log_id}: {e}")
            return False

    def clear_access_logs(self) -> int:
        """Clears all access log history."""
        if not self.is_online():
            return 0
        try:
            res = self.db["access_logs"].delete_many({})
            return res.deleted_count
        except Exception as e:
            logger.error(f"Failed to clear access logs: {e}")
            return 0

    def get_db_stats(self) -> Dict[str, Any]:
        """Calculates comprehensive database metrics for the administration dashboard."""
        if not self.is_online():
            return {
                "online": False,
                "db_name": self.db_name,
                "students_count": 0,
                "events_count": 0,
                "access_count": 0,
                "event_breakdown": {}
            }

        try:
            students_count = self.db["students"].count_documents({})
            events_count = self.db["security_events"].count_documents({})
            access_count = self.db["access_logs"].count_documents({})

            # Aggregate breakdown of events by type
            pipeline = [
                {"$group": {"_id": "$event_type", "count": {"$sum": 1}}}
            ]
            breakdown = {doc["_id"]: doc["count"] for doc in self.db["security_events"].aggregate(pipeline)}

            return {
                "online": True,
                "db_name": self.db_name,
                "uri": self.uri,
                "students_count": students_count,
                "events_count": events_count,
                "access_count": access_count,
                "event_breakdown": breakdown
            }
        except Exception as e:
            logger.error(f"Failed to retrieve database stats: {e}")
            return {
                "online": False,
                "error": str(e),
                "db_name": self.db_name,
                "students_count": 0,
                "events_count": 0,
                "access_count": 0,
                "event_breakdown": {}
            }
