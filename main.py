from __future__ import annotations

import argparse
import sys
from pathlib import Path

# Pastikan folder src/ dapat diimpor saat skrip dijalankan langsung
ROOT_DIR = Path(__file__).resolve().parent
SRC_DIR = ROOT_DIR / "src"
if str(SRC_DIR) not in sys.path:
    sys.path.insert(0, str(SRC_DIR))

from drowsiness_detection.alarm import AlarmPlayer, generate_default_alarm_wav
from drowsiness_detection.config import DetectionConfig
from drowsiness_detection.detector import DrowsinessDetector


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description="Deteksi kantuk real-time dengan YOLO dan alarm suara."
    )
    parser.add_argument(
        "--model",
        type=Path,
        default=Path("models/best.pt"),
        help="Path berkas bobot model YOLO (.pt). Default: models/best.pt",
    )
    parser.add_argument(
        "--source",
        type=str,
        default="0",
        help="Indeks webcam (misal '0') atau path berkas video. Default: 0",
    )
    parser.add_argument(
        "--conf",
        type=float,
        default=0.45,
        help="Ambang batas confidence deteksi YOLO (0.0-1.0). Default: 0.45",
    )
    parser.add_argument(
        "--duration",
        type=float,
        default=1.5,
        help="Durasi kantuk berturut-turut (detik) sebelum alarm berbunyi. Default: 1.5",
    )
    parser.add_argument(
        "--alarm",
        type=Path,
        default=Path("assets/alarm.wav"),
        help="Path berkas audio alarm (.wav/.mp3). Default: assets/alarm.wav",
    )
    parser.add_argument(
        "--volume",
        type=float,
        default=1.0,
        help="Volume alarm (0.0-1.0). Default: 1.0",
    )
    parser.add_argument(
        "--drowsy-keywords",
        nargs="+",
        default=None,
        help="Daftar kata kunci nama kelas YOLO yang dianggap mengantuk.",
    )
    parser.add_argument(
        "--no-display",
        action="store_true",
        help="Jalankan tanpa menampilkan jendela video OpenCV.",
    )
    parser.add_argument(
        "--test-alarm",
        action="store_true",
        help="Putar suara alarm selama 2,5 detik untuk menguji audio lalu keluar.",
    )
    parser.add_argument(
        "--generate-alarm",
        action="store_true",
        help="Buat berkas alarm bawaan (WAV) pada path --alarm lalu keluar.",
    )
    return parser


def main() -> int:
    parser = build_parser()
    args = parser.parse_args()

    if args.generate_alarm:
        output = generate_default_alarm_wav(args.alarm)
        print(f"Berkas alarm bawaan berhasil dibuat di: {output}")
        return 0

    if args.test_alarm:
        player = AlarmPlayer(sound_path=args.alarm, volume=args.volume)
        try:
            print(f"Menguji suara alarm dari '{args.alarm}'...")
            player.play_test(seconds=2.5)
        finally:
            player.close()
        return 0

    defaults = DetectionConfig()
    keywords = (
        tuple(args.drowsy_keywords)
        if args.drowsy_keywords
        else defaults.drowsy_keywords
    )
    config = DetectionConfig(
        model_path=args.model,
        source=args.source,
        conf_threshold=args.conf,
        drowsy_duration_sec=args.duration,
        alarm_path=args.alarm,
        alarm_volume=args.volume,
        drowsy_keywords=keywords,
        show_display=not args.no_display,
    )

    detector = DrowsinessDetector(config)
    try:
        detector.run()
    except KeyboardInterrupt:
        print("\nDeteksi dihentikan oleh pengguna.")
    except (FileNotFoundError, RuntimeError) as exc:
        print(f"Kesalahan: {exc}", file=sys.stderr)
        return 1
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
