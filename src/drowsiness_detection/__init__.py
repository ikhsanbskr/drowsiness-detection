"""Paket deteksi kantuk real-time berbasis YOLO dengan alarm suara."""

from .alarm import AlarmPlayer, generate_default_alarm_wav
from .config import DetectionConfig
from .detector import DrowsinessDetector, is_drowsy_label

__all__ = [
    "AlarmPlayer",
    "DetectionConfig",
    "DrowsinessDetector",
    "generate_default_alarm_wav",
    "is_drowsy_label",
]
