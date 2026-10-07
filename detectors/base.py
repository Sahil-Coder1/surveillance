"""
Abstract Base Detector Protocol.
"""

from abc import ABC, abstractmethod
from typing import Any


class BaseDetector(ABC):
    @abstractmethod
    def detect(self, frame: Any, **kwargs) -> Any:
        pass
