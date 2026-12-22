# Deteksi Kantuk *Real-Time* dengan YOLOv8

Sistem deteksi kantuk *real-time* menggunakan **YOLOv8n** dan **OpenCV** dengan peringatan alarm suara keras berbasis **Pygame**. Pelatihan model dilakukan di **Google Colab** menggunakan dataset **DrowsinessDetectionYolov8** dari Roboflow Universe, lalu bobot model (`best.pt`) dijalankan secara lokal melalui webcam.

## Fitur Utama

- **Deteksi Dua Kelas**: Mengenali kondisi **`Awake`** (terjaga) dan **`Drowsy`** (mengantuk) secara *real-time* menggunakan model `YOLOv8n`.
- **Evaluasi Durasi Temporal**: Menggunakan *grace period* 0,5 detik dan ambang durasi kantuk berturut-turut 1,5 detik (`--duration 1.5`) agar kedipan mata normal tidak memicu alarm.
- **Alarm Suara *Non-Blocking***: Memutar sirene WAV bawaan secara berulang melalui `pygame.mixer` tanpa menghambat laju bingkai (*frame rate*) video.
- **Tampilan HUD OpenCV**: Menampilkan *bounding box* beserta skor *confidence*, bilah progres (*progress bar*) durasi kantuk, status alarm, dan indikator FPS.

## Arsitektur & Pratinjau

### Arsitektur Sistem

![Arsitektur Sistem](docs/images/arsitektur-sistem.png)

### Desain Antarmuka HUD

![Desain Antarmuka HUD](docs/images/desain-antarmuka.png)

### Pelatihan Model di Google Colab

![Pelatihan Model di Google Colab](docs/images/colab-training.png)

## Performa Model

Model `yolov8n.pt` dilatih selama maksimal 50 *epoch* (`batch=16`, resolusi `640x640`, pengoptimal `AdamW`) pada GPU NVIDIA Tesla T4 di Google Colab. Berikut ringkasan metrik validasi terbaik pada 610 gambar validasi (`models/best.pt`):

| Metrik | Nilai |
| :--- | :--- |
| Precision | **97,78%** (`0,9778`) |
| Recall | **98,76%** (`0,9876`) |
| mAP@0.50 | **99,29%** (`0,9929`) |
| mAP@0.50-95 | **87,27%** (`0,8727`) |
| Kecepatan Inferensi (lokal) | **~9,07 ms/frame** (**~110,2 FPS** pada NVIDIA GeForce RTX 2050) |

## Struktur Proyek

```text
drowsiness-detection/
├── assets/
│   └── alarm.wav                  # Efek suara alarm sirene bawaan
├── docs/
│   └── images/
│       ├── arsitektur-sistem.png  # Diagram alur arsitektur sistem
│       ├── colab-training.png     # Tangkapan layar pelatihan di Google Colab
│       └── desain-antarmuka.png   # Ilustrasi antarmuka HUD deteksi
├── models/
│   └── .gitkeep                   # Simpan berkas best.pt hasil training di sini
├── notebooks/
│   └── train_drowsiness_yolo.ipynb # Notebook pelatihan YOLOv8 di Google Colab
├── src/
│   └── drowsiness_detection/
│       ├── __init__.py
│       ├── alarm.py               # Pembuat & pemutar audio alarm non-blocking
│       ├── config.py              # Konfigurasi ambang batas & parameter deteksi
│       └── detector.py            # Loop inferensi webcam + HUD + pemicu alarm
├── main.py                        # Titik masuk CLI aplikasi lokal
├── pyproject.toml
├── requirements.txt
└── README.md
```

## Langkah 1: Latih Model di Google Colab

1. Unggah dan buka [`notebooks/train_drowsiness_yolo.ipynb`](notebooks/train_drowsiness_yolo.ipynb) di [Google Colab](https://colab.research.google.com/).
2. Aktifkan akselerasi GPU melalui menu **Runtime -> Change runtime type -> T4 GPU**.
3. Ambil kode unduhan dataset **DrowsinessDetectionYolov8** (*CTUFinalThesis*) dari [Roboflow Universe](https://universe.roboflow.com) (format **YOLOv8**), lalu isi `ROBOFLOW_API_KEY` pada sel unduhan dataset.
4. Jalankan seluruh sel hingga pelatihan selesai dan berkas `best.pt` terunduh.

## Langkah 2: Simpan Model ke Proyek Lokal

Pindahkan berkas `best.pt` yang sudah diunduh dari Google Colab ke lokasi berikut:

```text
models/best.pt
```

## Langkah 3: Pasang Dependensi Lokal

Mesin ini memiliki GPU **NVIDIA GeForce RTX 2050**, sehingga inferensi YOLOv8 secara lokal dapat berjalan cepat di GPU maupun CPU.

Menggunakan `uv` (disarankan, otomatis memakai Python 3.12 sesuai `pyproject.toml`):

```bash
uv sync
```

Atau menggunakan `pip` di dalam *virtual environment* Python 3.11 / 3.12:

```bash
pip install -r requirements.txt
```

## Langkah 4: Uji Alarm dan Jalankan Deteksi

Uji suara alarm terlebih dahulu untuk memastikan volume perangkat audio sesuai:

```bash
uv run python main.py --test-alarm
```

Jalankan deteksi kantuk melalui webcam bawaan:

```bash
uv run python main.py
```

### Opsi CLI yang Tersedia

- `--model models/best.pt` : Lokasi berkas bobot YOLO (`.pt`).
- `--source 0` : Indeks webcam (`0`, `1`, ...) atau *path* berkas video uji.
- `--conf 0.45` : Ambang batas *confidence* deteksi YOLO.
- `--duration 1.5` : Durasi kantuk berturut-turut (detik) sebelum alarm berbunyi, agar kedipan normal tidak memicu alarm.
- `--alarm assets/alarm.wav` : Lokasi berkas audio alarm.
- `--volume 1.0` : Volume alarm (`0.0` sampai `1.0`).
- `--drowsy-keywords ...` : Daftar kata kunci nama kelas YOLO yang dianggap indikator mengantuk.
- `--no-display` : Jalankan tanpa jendela tampilan OpenCV.
- `--generate-alarm` : Buat ulang berkas `assets/alarm.wav` bawaan.

Tekan tombol **`q`** pada jendela video atau **`Ctrl+C`** di terminal untuk menghentikan program.

## Mengganti Efek Suara Alarm

Anda dapat mengganti `assets/alarm.wav` dengan efek suara keras pilihan Anda sendiri (format `.wav` atau `.mp3`), atau langsung mengarahkan argumen `--alarm`:

```bash
uv run python main.py --alarm path/ke/sirine-keras.mp3
```
