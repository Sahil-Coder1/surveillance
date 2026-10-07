"""
MongoDB Database Manager with Graceful Offline Degradation.
"""

import logging
from typing import Dict, Any, Optional
import pymongo

logger = logging.getLogger("Surveillance.Database")


class DatabaseManager:
    """
    Manages MongoDB persistence for registered student and personnel records.
    Degrades gracefully if MongoDB is unavailable without crashing the system.
    """
    def __init__(self, uri: str = "mongodb://localhost:27017", db_name: str = "campus_surveillance"):
        self.uri = uri
        self.db_name = db_name
        self.client: Optional[pymongo.MongoClient] = None
        self.db: Optional[Any] = None
        self.online: bool = False

        self.connect()

    def connect(self) -> bool:
        """Attempts connection to MongoDB instance with a short timeout."""
        try:
            self.client = pymongo.MongoClient(self.uri, serverSelectionTimeoutMS=2000)
            self.client.server_info()
            self.db = self.client[self.db_name]
            self.online = True
            logger.info("MongoDB database connection established.")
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
            return self.db["students"].find_one({"student_id": student_id})
        except Exception as e:
            logger.error(f"Failed to query student profile: {e}")
            return None
