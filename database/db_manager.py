import logging
from typing import Dict, Any, Optional
import pymongo

# Configure logging
logger = logging.getLogger("SurveillanceSystem")
if not logger.handlers:
    handler = logging.StreamHandler()
    formatter = logging.Formatter('%(asctime)s - %(name)s - %(levelname)s - %(message)s')
    handler.setFormatter(formatter)
    logger.addHandler(handler)
logger.setLevel(logging.INFO)


class DatabaseManager:
    """
    Manages connections and transactions with the MongoDB database.
    Provides graceful degradation to local files if MongoDB is not available.
    """
    def __init__(self, uri: str = "mongodb://localhost:27017", db_name: str = "campus_surveillance"):
        self.uri = uri
        self.db_name = db_name
        self.client = None
        self.db = None
        self.online = False
        
        self.connect()

    def connect(self) -> bool:
        """
        Attempt to connect to the MongoDB instance.
        """
        try:
            # Short timeout to avoid blocking startup if MongoDB is down
            self.client = pymongo.MongoClient(self.uri, serverSelectionTimeoutMS=2000)
            # Force server check
            self.client.server_info()
            self.db = self.client[self.db_name]
            self.online = True
            logger.info("Successfully connected to MongoDB database.")
            return True
        except Exception as e:
            logger.warning(f"MongoDB connection failed: {e}. Graceful fallback to local storage mode.")
            self.client = None
            self.db = None
            self.online = False
            return False

    def is_online(self) -> bool:
        """
        Return the connection status of the MongoDB instance.
        """
        if not self.online:
            # Try to reconnect
            return self.connect()
        try:
            self.client.server_info()
            return True
        except Exception:
            self.online = False
            return False

    def insert_student(self, student_data: Dict[str, Any]) -> bool:
        """
        Upsert a student profile record.
        """
        if not self.is_online():
            logger.warning("MongoDB is offline. Skipping metadata write to database.")
            return False

        try:
            students_col = self.db["students"]
            students_col.update_one(
                {"student_id": student_data["student_id"]},
                {"$set": student_data},
                upsert=True
            )
            logger.info(f"Successfully upserted profile for student: {student_data['name']} (ID: {student_data['student_id']}) in MongoDB.")
            return True
        except Exception as e:
            logger.error(f"Failed to write student profile to MongoDB: {e}")
            return False

    def get_student(self, student_id: str) -> Optional[Dict[str, Any]]:
        """
        Retrieve a student profile by Student ID.
        """
        if not self.is_online():
            return None
        try:
            return self.db["students"].find_one({"student_id": student_id})
        except Exception as e:
            logger.error(f"Failed to query student from MongoDB: {e}")
            return None
