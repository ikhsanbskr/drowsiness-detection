"""Konfigurasi default untuk detektor kantuk dan pemutar alarm."""

from dataclasses import dataclass
from pathlib import Path


@dataclass(slots=True)
class DetectionConfig:
    """Menyimpan parameter konfigurasi inferensi YOLO dan pemicu alarm."""

    model_path: Path = Path("models/best.pt")
    source: str = "0"
    conf_threshold: float = 0.45
    drowsy_duration_sec: float = 1.5
    reset_grace_sec: float = 0.5
    alarm_path: Path = Path("assets/alarm.wav")
    alarm_volume: float = 1.0
    drowsy_keywords: tuple[str, ...] = (
        "drowsy",
        "drowsiness",
        "sleep",
        "closed",
        "yawn",
        "fatigue",
    )
    window_name: str = "Deteksi Kantuk (YOLO)"
    show_display: bool = True
