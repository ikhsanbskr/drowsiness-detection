"""Detektor kantuk real-time berbasis YOLO dan OpenCV."""

from __future__ import annotations

import time
from typing import Any

from .alarm import AlarmPlayer
from .config import DetectionConfig


def is_drowsy_label(label: str, keywords: tuple[str, ...]) -> bool:
    """Memeriksa apakah nama kelas YOLO termasuk indikator mengantuk."""
    normalized = label.strip().lower()
    return any(keyword.lower() in normalized for keyword in keywords)


class DrowsinessDetector:
    """Menjalankan inferensi YOLO pada webcam/video dan memicu alarm saat mengantuk."""

    def __init__(self, config: DetectionConfig) -> None:
        self.config = config
        self.alarm = AlarmPlayer(
            sound_path=config.alarm_path,
            volume=config.alarm_volume,
        )

    def _validate_model_path(self) -> None:
        if self.config.model_path.exists():
            return
        raise FileNotFoundError(
            f"Berkas model tidak ditemukan di '{self.config.model_path}'.\n"
            "Silakan latih model terlebih dahulu menggunakan notebook "
            "'notebooks/train_drowsiness_yolo.ipynb' di Google Colab, "
            "lalu unduh 'best.pt' dan simpan ke folder 'models/best.pt'."
        )

    def _parse_source(self) -> int | str:
        return int(self.config.source) if self.config.source.isdigit() else self.config.source

    def run(self) -> None:
        """Memulai loop deteksi real-time hingga pengguna menekan 'q' atau Ctrl+C."""
        self._validate_model_path()

        import cv2
        from ultralytics import YOLO

        model = YOLO(str(self.config.model_path))
        cap = cv2.VideoCapture(self._parse_source())
        if not cap.isOpened():
            raise RuntimeError(
                f"Gagal membuka sumber video/webcam: '{self.config.source}'."
            )

        drowsy_start_time: float | None = None
        last_drowsy_time: float | None = None
        prev_frame_time = time.monotonic()

        try:
            while True:
                ok, frame = cap.read()
                if not ok:
                    break

                now = time.monotonic()
                dt = max(now - prev_frame_time, 1e-6)
                fps = 1.0 / dt
                prev_frame_time = now

                results = model.predict(
                    source=frame,
                    conf=self.config.conf_threshold,
                    verbose=False,
                )
                result = results[0]

                detections, frame_has_drowsy = self._extract_detections(result, model.names)

                drowsy_elapsed = 0.0
                if frame_has_drowsy:
                    if drowsy_start_time is None:
                        drowsy_start_time = now
                    last_drowsy_time = now
                    drowsy_elapsed = now - drowsy_start_time
                else:
                    if (
                        last_drowsy_time is not None
                        and (now - last_drowsy_time) <= self.config.reset_grace_sec
                    ):
                        # Masih dalam masa tenggang antar-frame agar kedipan/noise singkat tidak mereset timer
                        drowsy_elapsed = (
                            now - drowsy_start_time if drowsy_start_time is not None else 0.0
                        )
                    else:
                        drowsy_start_time = None
                        last_drowsy_time = None
                        self.alarm.stop()

                if drowsy_elapsed >= self.config.drowsy_duration_sec:
                    self.alarm.start()

                if self.config.show_display:
                    self._draw_hud(
                        cv2=cv2,
                        frame=frame,
                        detections=detections,
                        frame_has_drowsy=frame_has_drowsy,
                        drowsy_elapsed=drowsy_elapsed,
                        fps=fps,
                        now=now,
                    )
                    cv2.imshow(self.config.window_name, frame)
                    if (cv2.waitKey(1) & 0xFF) == ord("q"):
                        break
        finally:
            self.alarm.close()
            cap.release()
            cv2.destroyAllWindows()

    def _extract_detections(
        self,
        result: Any,
        names: dict[int, str] | list[str],
    ) -> tuple[list[tuple[int, int, int, int, str, float, bool]], bool]:
        detections: list[tuple[int, int, int, int, str, float, bool]] = []
        frame_has_drowsy = False

        if result.boxes is None:
            return detections, frame_has_drowsy

        for box in result.boxes:
            cls_id = int(box.cls[0].item())
            conf = float(box.conf[0].item())
            x1, y1, x2, y2 = (int(v) for v in box.xyxy[0].tolist())
            label = (
                names[cls_id]
                if isinstance(names, (dict, list)) and cls_id < len(names)
                else str(cls_id)
            )
            drowsy = is_drowsy_label(label, self.config.drowsy_keywords)
            if drowsy:
                frame_has_drowsy = True
            detections.append((x1, y1, x2, y2, label, conf, drowsy))

        return detections, frame_has_drowsy

    def _draw_hud(
        self,
        cv2: Any,
        frame: Any,
        detections: list[tuple[int, int, int, int, str, float, bool]],
        frame_has_drowsy: bool,
        drowsy_elapsed: float,
        fps: float,
        now: float,
    ) -> None:
        height, width = frame.shape[:2]

        for x1, y1, x2, y2, label, conf, drowsy in detections:
            color = (0, 0, 255) if drowsy else (0, 200, 0)
            cv2.rectangle(frame, (x1, y1), (x2, y2), color, 2)
            text = f"{label} {conf:.2f}"
            cv2.putText(
                frame,
                text,
                (x1, max(20, y1 - 8)),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.6,
                color,
                2,
                cv2.LINE_AA,
            )

        if self.alarm.is_playing:
            status_text = "ALARM AKTIF"
            status_color = (0, 0, 255)
        elif frame_has_drowsy or drowsy_elapsed > 0.0:
            status_text = "MENGANTUK"
            status_color = (0, 215, 255)
        else:
            status_text = "TERJAGA"
            status_color = (0, 200, 0)

        # Panel status di kiri atas
        cv2.rectangle(frame, (12, 12), (340, 108), (20, 20, 20), -1)
        cv2.putText(
            frame,
            f"Status: {status_text}",
            (22, 40),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.7,
            status_color,
            2,
            cv2.LINE_AA,
        )
        cv2.putText(
            frame,
            f"Durasi kantuk: {drowsy_elapsed:.1f}s / {self.config.drowsy_duration_sec:.1f}s",
            (22, 66),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.52,
            (230, 230, 230),
            1,
            cv2.LINE_AA,
        )
        cv2.putText(
            frame,
            f"FPS: {fps:.1f}  |  Tekan 'q' untuk keluar",
            (22, 92),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.48,
            (180, 180, 180),
            1,
            cv2.LINE_AA,
        )

        # Progress bar durasi kantuk
        ratio = min(1.0, drowsy_elapsed / max(self.config.drowsy_duration_sec, 0.1))
        bar_x1, bar_y1, bar_x2, bar_y2 = 12, 114, 340, 124
        cv2.rectangle(frame, (bar_x1, bar_y1), (bar_x2, bar_y2), (50, 50, 50), -1)
        fill_x2 = int(bar_x1 + (bar_x2 - bar_x1) * ratio)
        if fill_x2 > bar_x1:
            cv2.rectangle(frame, (bar_x1, bar_y1), (fill_x2, bar_y2), status_color, -1)

        # Bingkai merah berkedip saat alarm aktif
        if self.alarm.is_playing:
            if int(now * 4) % 2 == 0:
                cv2.rectangle(frame, (0, 0), (width - 1, height - 1), (0, 0, 255), 10)
            banner_text = "PERINGATAN: TERDETEKSI MENGANTUK!"
            cv2.rectangle(frame, (12, height - 56), (width - 12, height - 14), (0, 0, 200), -1)
            cv2.putText(
                frame,
                banner_text,
                (24, height - 27),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.75,
                (255, 255, 255),
                2,
                cv2.LINE_AA,
            )
