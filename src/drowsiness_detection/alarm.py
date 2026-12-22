"""Utilitas pembuatan dan pemutaran efek suara alarm keras."""

from __future__ import annotations

import math
import struct
import time
import wave
from pathlib import Path


def generate_default_alarm_wav(
    output_path: Path,
    duration_sec: float = 2.0,
    sample_rate: int = 44100,
) -> Path:
    """Membuat berkas WAV sirene dua nada yang keras memakai pustaka standar.

    Menggunakan kombinasi frekuensi 880 Hz dan 1320 Hz beserta harmonik
    agar suara peringatan terdengar nyaring dan jelas.
    """
    output_path = Path(output_path)
    output_path.parent.mkdir(parents=True, exist_ok=True)

    total_samples = int(duration_sec * sample_rate)
    switch_samples = int(0.25 * sample_rate)  # Berganti nada setiap 0,25 detik
    peak_amplitude = 0.92 * 32767.0
    fade_samples = int(0.01 * sample_rate)

    frames = bytearray()
    for i in range(total_samples):
        t = i / sample_rate
        base_freq = 880.0 if (i // switch_samples) % 2 == 0 else 1320.0

        # Campuran gelombang dasar + harmonik ke-2 dan ke-3 agar lebih menonjol
        sample = (
            0.65 * math.sin(2.0 * math.pi * base_freq * t)
            + 0.25 * math.sin(2.0 * math.pi * (base_freq * 2.0) * t)
            + 0.10 * math.sin(2.0 * math.pi * (base_freq * 3.0) * t)
        )

        # Envelope halus di awal dan akhir segmen agar tidak menimbulkan bunyi klik
        pos_in_seg = i % switch_samples
        envelope = 1.0
        if pos_in_seg < fade_samples:
            envelope = pos_in_seg / fade_samples
        elif pos_in_seg > switch_samples - fade_samples:
            envelope = (switch_samples - pos_in_seg) / fade_samples

        pcm_value = int(max(-32767, min(32767, sample * envelope * peak_amplitude)))
        frames.extend(struct.pack("<h", pcm_value))

    with wave.open(str(output_path), "wb") as wav_file:
        wav_file.setnchannels(1)
        wav_file.setsampwidth(2)
        wav_file.setframerate(sample_rate)
        wav_file.writeframes(bytes(frames))

    return output_path


class AlarmPlayer:
    """Pemutar suara alarm non-blocking berbasis pygame.mixer."""

    def __init__(self, sound_path: Path, volume: float = 1.0) -> None:
        self.sound_path = Path(sound_path)
        self.volume = max(0.0, min(1.0, volume))
        self._is_playing = False
        self._initialized = False
        self._pygame = None
        self._sound = None

    @property
    def is_playing(self) -> bool:
        return self._is_playing

    def _ensure_ready(self) -> None:
        if self._initialized:
            return

        if not self.sound_path.exists():
            generate_default_alarm_wav(self.sound_path)

        import pygame

        pygame.mixer.init(frequency=44100, size=-16, channels=1, buffer=512)
        sound = pygame.mixer.Sound(str(self.sound_path))
        sound.set_volume(self.volume)

        self._pygame = pygame
        self._sound = sound
        self._initialized = True

    def start(self) -> None:
        """Memulai pemutaran alarm secara berulang jika belum berbunyi."""
        if self._is_playing:
            return
        self._ensure_ready()
        assert self._sound is not None
        self._sound.play(loops=-1)
        self._is_playing = True

    def stop(self) -> None:
        """Menghentikan alarm seketika jika sedang berbunyi."""
        if not self._is_playing or self._sound is None:
            self._is_playing = False
            return
        self._sound.stop()
        self._is_playing = False

    def play_test(self, seconds: float = 2.5) -> None:
        """Memutar suara alarm sementara untuk pengujian perangkat audio."""
        self.start()
        try:
            time.sleep(max(0.1, seconds))
        finally:
            self.stop()

    def close(self) -> None:
        """Membersihkan sumber daya mixer pygame."""
        self.stop()
        if self._initialized and self._pygame is not None:
            self._pygame.mixer.quit()
            self._initialized = False
            self._sound = None
