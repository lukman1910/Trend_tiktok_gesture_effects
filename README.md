# Gesture Effects

Aplikasi efek visual menggunakan webcam yang merespons gestur tangan. Project ini dibuat dengan Python, OpenCV, dan MediaPipe.

## Fitur dan Gestur

| Gestur                                      | Efek                                |
| ------------------------------------------- | ----------------------------------- |
| Jempol ke bawah                             | Hujan                               |
| Finger-heart atau dua tangan membentuk hati | Love                                |
| Gestur rock                                 | Disko                               |
| Telunjuk lurus, jari lainnya menekuk        | Laser yang mengikuti ujung telunjuk |
| Jempol ke atas                              | Confetti                            |
| Telapak tangan terbuka                      | Salju                               |

Tahan gestur sejenak agar terdeteksi dengan stabil.

## Persyaratan

- Python sudah terinstal.
- Webcam terhubung dan dapat digunakan.
- Koneksi internet diperlukan saat pertama kali program dijalankan untuk mengunduh model MediaPipe.

## Instalasi dan Cara Menjalankan

### 1. Buka project

Buka folder project di Visual Studio Code, lalu pilih **Terminal → New Terminal**.

### 2. Instal library

Jalankan perintah berikut di terminal:

```bash
python -m pip install opencv-python mediapipe numpy
```

Jika perintah `python` tidak dikenali di Windows, gunakan:

```bash
py -m pip install opencv-python mediapipe numpy
```

### 3. Jalankan program

Pastikan terminal berada di folder yang berisi file `gesture_effects.py`, lalu jalankan:

```bash
python gesture_effects.py
```

Jika menggunakan Windows dan perintah `python` tidak dikenali, jalankan:

```bash
py gesture_effects.py
```

Pada penggunaan pertama, program akan mengunduh file `hand_landmarker.task` secara otomatis dan menyimpannya di folder yang sama dengan file program. File tersebut tidak perlu diunduh atau disiapkan secara manual.

## Menggunakan Aplikasi

- Izinkan akses webcam jika diminta.
- Tunjukkan salah satu gestur yang tercantum pada bagian **Fitur dan Gestur**.
- Tekan tombol **`q`** pada jendela kamera untuk keluar.

## Pemecahan Masalah

### Kamera tidak bisa dibuka

Pastikan webcam terhubung, izinkan akses kamera, dan tutup aplikasi lain yang mungkin sedang menggunakan kamera.

Jika komputer memiliki beberapa kamera, Anda dapat mengganti indeks kamera pada kode:

```python
cap = cv2.VideoCapture(0)
```

Coba ganti `0` menjadi `1` jika kamera yang digunakan berbeda.

### Library tidak ditemukan

Pastikan instalasi library berhasil. Jalankan kembali:

```bash
python -m pip install opencv-python mediapipe numpy
```

### Model gagal diunduh

Pastikan koneksi internet tersedia, lalu jalankan ulang program.
