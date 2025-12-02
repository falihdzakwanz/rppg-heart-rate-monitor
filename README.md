# Real-time Remote Photoplethysmography (rPPG) Heart Rate Monitor

Sistem deteksi detak jantung real-time menggunakan kamera webcam tanpa kontak fisik, dibangun untuk mata kuliah Sistem Teknologi Multimedia, Institut Teknologi Sumatera.

## 📋 Deskripsi Proyek

Proyek ini mengimplementasikan teknologi Remote Photoplethysmography (rPPG) untuk mendeteksi detak jantung seseorang secara real-time menggunakan kamera webcam. Sistem ini menganalisis perubahan warna kulit yang sangat kecil akibat aliran darah untuk mengestimasi BPM (Beats Per Minute).

### Fitur Utama

✅ **Real-time Processing** dengan adaptive FPS (60→30→20→15 fps auto-fallback)  
✅ **Dual-Window Estimation** (Fast 10s + Slow 30s) untuk responsif dan akurat  
✅ **POS Signal Extraction** (Plane-Orthogonal-to-Skin) tahan terhadap gerakan  
✅ **Multi-ROI Fusion** (dahi, pipi kiri, pipi kanan) dengan weighted averaging  
✅ **Hybrid Motion Detection** (optical flow + signal variance)  
✅ **Multi-Layer Lighting Compensation** (CLAHE + chrominance + sudden change detection)  
✅ **Skin Segmentation** YCbCr color space untuk isolasi area kulit  
✅ **Adaptive Bandpass Filtering** dengan Butterworth filter  
✅ **Auto-Reconnect Camera** dengan exponential backoff  
✅ **Comprehensive Logging** dengan rotating file handler  
✅ **Real-time Visualization Dashboard** dengan 6 subplot interaktif

## 🏗️ Struktur Folder

```
rPPG-Sistem-Teknologi-Multimedia/
├── src/                      # 📁 Source code utama
│   ├── __init__.py          # Package initializer
│   ├── main.py              # Entry point aplikasi & orchestration
│   ├── config.py            # Konfigurasi parameter sistem
│   ├── camera_handler.py    # Pengelolaan kamera & capture thread
│   ├── face_detector.py     # Deteksi wajah dengan MediaPipe
│   ├── lighting_handler.py  # Kompensasi pencahayaan (CLAHE)
│   ├── motion_detector.py   # Deteksi gerakan optical flow
│   ├── pos_extractor.py     # Ekstraksi sinyal POS & multi-ROI fusion
│   ├── signal_processor.py  # Pemrosesan sinyal & estimasi BPM
│   ├── utils.py             # Fungsi utilitas (SNR, SQI, detrending)
│   └── visualizer.py        # Dashboard visualisasi 4-panel
├── logs/                     # 📄 Log file aplikasi (auto-generated)
│   └── rppg_session_*.log   # Log per session dengan timestamp
├── run.py                    # 🚀 Launcher utama (jalankan file ini!)
├── requirements.txt          # 📦 Dependencies Python
├── README.md                # 📖 Dokumentasi lengkap (file ini)
├── QUICKSTART.md            # ⚡ Panduan cepat untuk pemula
└── .gitignore               # Git ignore rules
```

### Penjelasan Komponen Utama:

#### **Core Processing Modules:**
- `main.py` - Orchestrator yang mengelola 3 threads dan komunikasi antar komponen
- `signal_processor.py` - Jantung sistem: filtering, FFT, BPM estimation
- `pos_extractor.py` - Implementasi algoritma POS untuk ekstraksi sinyal rPPG

#### **Input & Detection:**
- `camera_handler.py` - Adaptive FPS, auto-reconnect, frame preprocessing
- `face_detector.py` - MediaPipe Face Mesh untuk 468 landmark points
- `lighting_handler.py` - CLAHE dan deteksi perubahan pencahayaan mendadak

#### **Quality & Robustness:**
- `motion_detector.py` - Optical flow + signal variance untuk deteksi gerakan
- `utils.py` - Metrics (SNR, SQI) dan signal processing utilities

#### **Output & Visualization:**
- `visualizer.py` - Real-time dashboard dengan 4 subplot interaktif
- `logs/` - Structured logging untuk debugging dan analysis

---

## 🎯 Perbedaan dengan Demo di Kelas

### 📌 Rangkuman Singkat

| Aspek | Demo Kelas | Implementasi Ini |
|-------|-----------|------------------|
| **Algoritma** | POS (Plane-Orthogonal-to-Skin) | POS (Plane-Orthogonal-to-Skin) |
| **ROI** | Single (full face) | Multi-ROI (3 regions) + weighted fusion |
| **Window** | Fixed single window | Dual adaptive (Fast 10s + Slow 30s) |
| **Motion** | ❌ Tidak ada | ✅ Optical flow + signal variance |
| **Lighting** | ❌ tidak ada | ✅ CLAHE + sudden change detection |
| **FPS** | Fixed | Adaptive cascade (60→30→20→15) |
| **Threading** | Single thread | 3 threads (capture, process, viz) |
| **Visualisasi** | Text overlay | 4-panel dashboard professional |
| **Logging** | Print statements | Structured rotating logs |
| **Error Recovery** | Crash on disconnect | Auto-reconnect + graceful degradation |

### 📊 Detail Perbandingan

Implementasi ini melampaui demo dasar di kelas dengan 10 peningkatan signifikan:

### 1. **Metode POS (Plane-Orthogonal-to-Skin)**
- **Demo kelas**: Menggunakan algoritma POS
- **Implementasi ini**: Menggunakan algoritma POS

### 2. **Dual-Window Adaptive Strategy**
- **Demo kelas**: Single window processing dengan ukuran fixed
- **Implementasi ini**: Dual-window parallel (Fast 10s + Slow 30s) dengan intelligent switching berdasarkan Signal Quality Index

### 3. **Multi-ROI Fusion dengan Weighted Averaging**
- **Demo kelas**: Single ROI (full face) tanpa membuang area non-kulit
- **Implementasi ini**: 3 ROI (forehead, left cheek, right cheek) dengan quality-based weighted fusion untuk robustness

### 4. **Hybrid Motion Detection**
- **Demo kelas**: Tidak ada motion handling
- **Implementasi ini**: Kombinasi optical flow Farneback + signal variance dengan grace period 3 detik dan BPM holding selama motion

### 5. **Multi-Layer Lighting Robustness**
- **Demo kelas**: tidak ada
- **Implementasi ini**: 
  - CLAHE (Contrast Limited Adaptive Histogram Equalization)
  - Chrominance-based processing (POS inherently robust)
  - Sudden lighting change detection dengan grace period
  - Per-frame normalization

### 6. **Adaptive FPS dan Auto-Reconnect**
- **Demo kelas**: Fixed FPS
- **Implementasi ini**: 
  - Auto-detection FPS cascade [60, 30, 20, 15] dengan performance validation
  - Auto-reconnect dengan exponential backoff jika camera disconnect
  - Graceful degradation

### 7. **Advanced Signal Processing Pipeline**
- **Demo kelas**: Bandpass filter
- **Implementasi ini**:
  - Detrending dengan smoothness priors
  - Butterworth bandpass filter (0.67-4.0 Hz)
  - Cross-validation FFT vs time-domain peak detection
  - Temporal smoothing dengan exponential moving average
  - Physiological range validation (40-240 BPM)

### 8. **Comprehensive Visualization Dashboard**
- **Demo kelas**: Gambar chart sederhana
- **Implementasi ini**: 6-panel dashboard dengan:
  - Video feed + ROI overlay berwarna
  - Raw vs filtered signal plots
  - FFT frequency spectrum dengan peak marker
  - Dual BPM history (fast/slow) 60 detik
  - Real-time status panel
  - Performance metrics (FPS, latency)

### 9. **Professional Logging dan Monitoring**
- **Demo kelas**: Print statements
- **Implementasi ini**:
  - Structured logging dengan rotating file handler
  - Optional CSV data export untuk post-analysis
  - Performance profiling dan bottleneck detection
  - Error tracking dan recovery logging

### 10. **Threaded Architecture**
- **Demo kelas**: Single-threaded sequential processing
- **Implementasi ini**: Multi-threaded dengan:
  - Dedicated capture thread (30-60 fps)
  - Dedicated processing thread
  - Main visualization thread
  - Queue-based communication (thread-safe)

---

## 🏗️ Arsitektur Sistem

```
┌─────────────────────────────────────────────────────────────────┐
│                     MAIN THREAD (main.py)                       │
│                 Orchestration & Visualization                   │
└────────────┬────────────────────────────────────┬───────────────┘
             │                                    │
     ┌───────▼────────┐                  ┌────────▼──────────┐
     │ CAPTURE THREAD │                  │ PROCESSING THREAD │
     │ camera_handler │                  │ signal_processor  │
     │ lighting_handler│                 │ face_detector     │
     │                │                  │ pos_extractor     │
     │ [60/30/15 FPS] │                  │ motion_detector   │
     └───────┬────────┘                  └────────┬──────────┘
             │                                    │
             │  frame_queue (maxsize=5)           │
             └──────────────►Queue◄───────────────┘
                                │
                                ▼
                         result_queue
                                │
                                ▼
                    ┌──────────────────────┐
                    │   VISUALIZATION      │
                    │   visualizer.py      │
                    │   Matplotlib 6-panel │
                    └──────────────────────┘

Threading Architecture:
━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━
1. Capture Thread:   Reads frames → CLAHE → Lighting detection → Queue
2. Processing Thread: Face detection → ROI extraction → POS signal →
                     Motion detection → Signal processing → BPM estimation
3. Main Thread:      Consumes results → Updates visualization → User input

Queue Communication:
━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━
- frame_queue:   Capture → Processing (bounded, drop if full)
- result_queue:  Processing → Visualization (non-blocking)
- control_queue: Main → All threads (stop signals)
```

## Signal Processing Pipeline

```
Raw Frame (BGR)
    ↓
CLAHE Preprocessing (lighting_handler)
    ↓
Face Detection (MediaPipe Face Mesh 468 landmarks)
    ↓
ROI Extraction (Forehead, Left/Right Cheek)
    ↓
Skin Segmentation (YCbCr color space)
    ↓
Spatial RGB Averaging per ROI
    ↓
POS Signal Extraction (R-G and R+G-2B projection)
    ↓
Multi-ROI Weighted Fusion (based on SQI)
    ↓
Dual Buffer Storage (Fast: 300 frames, Slow: 900 frames @ 30fps)
    ↓
Signal Detrending (Smoothness Priors)
    ↓
Butterworth Bandpass Filter (0.67-4.0 Hz, Order 4)
    ↓
BPM Estimation:
  ├─► FFT Peak Detection (frequency domain)
  └─► Peak Detection (time domain with scipy.find_peaks)
    ↓
Cross-Validation (check agreement < 5 BPM tolerance)
    ↓
Temporal Smoothing (Exponential Moving Average α=0.3)
    ↓
Intelligent Switching (Slow if SQI>0.8, else Fast)
    ↓
Final BPM Output (40-240 BPM validated)
```

## 📦 Instalasi

### Requirements

- Python 3.8+
- Webcam
- Windows/Linux/MacOS

### Install Dependencies

```bash
cd "d:\rPPG Sistem Teknologi Multimedia"
pip install -r requirements.txt
```

Dependencies yang diinstall:
- `opencv-python>=4.8.0` - Computer vision dan video processing
- `mediapipe>=0.10.0` - Face mesh detection
- `numpy>=1.24.0` - Numerical computing
- `scipy>=1.11.0` - Signal processing (filtering, FFT, peak detection)
- `matplotlib>=3.7.0` - Visualization dashboard
- `psutil>=5.9.0` - Performance monitoring (optional)

## 🚀 Cara Menjalankan

### Basic Usage

```bash
python run.py
```

### Struktur Folder

```
rPPG-Sistem-Teknologi-Multimedia/
├── src/                      # Source code utama
│   ├── __init__.py          # Package initializer
│   ├── main.py              # Entry point aplikasi
│   ├── config.py            # Konfigurasi parameter
│   ├── camera_handler.py    # Pengelolaan kamera
│   ├── face_detector.py     # Deteksi wajah MediaPipe
│   ├── lighting_handler.py  # Kompensasi pencahayaan
│   ├── motion_detector.py   # Deteksi gerakan
│   ├── pos_extractor.py     # Ekstraksi sinyal POS
│   ├── signal_processor.py  # Pemrosesan sinyal & BPM
│   ├── utils.py             # Fungsi utilitas
│   └── visualizer.py        # Dashboard visualisasi
├── logs/                     # Log file aplikasi
├── run.py                    # Launcher utama
├── requirements.txt          # Dependencies
├── README.md                # Dokumentasi lengkap
├── QUICKSTART.md            # Panduan cepat
└── .gitignore               # Git ignore rules
```

### Kontrol Aplikasi

- **ESC**: Stop aplikasi
- **Close window**: Stop aplikasi

### Output

Aplikasi akan menampilkan:
1. **Real-time video** dengan ROI overlay berwarna
2. **Signal plot** (raw vs filtered)
3. **Frequency spectrum** dengan peak marker
4. **BPM history** 60 detik terakhir
5. **Status panel** dengan metrics

Log files tersimpan di folder `logs/`:
- `rppg_session_YYYYMMDD_HHMMSS.log` - Detailed logs
- `signal_data_YYYYMMDD_HHMMSS.csv` - Signal data (jika enabled)

## ⚙️ Konfigurasi

Edit `config.py` untuk menyesuaikan parameter:

### Camera Settings

```python
CAMERA_ID = 0  # ID camera (0 untuk default webcam)
TARGET_FPS = [60, 30, 20, 15]  # Priority order FPS cascade
RESOLUTION = (1280, 720)  # Target resolution
```

### Signal Processing

```python
WINDOW_FAST_DURATION = 10  # Fast window (detik)
WINDOW_SLOW_DURATION = 30  # Slow window (detik)
BANDPASS_LOW = 0.67  # 40 BPM
BANDPASS_HIGH = 4.0  # 240 BPM
```

### Motion Detection

```python
OPTICAL_FLOW_THRESHOLD = 2.0  # Pixel motion threshold
MOTION_GRACE_PERIOD = 3.0  # Detik sebelum resume
MOTION_HOLD_DURATION = 10.0  # Max hold BPM saat motion
```

### Signal Quality

```python
SQI_THRESHOLD_HIGH = 0.8  # Switch ke slow window
SQI_THRESHOLD_LOW = 0.4   # Pause estimation
SNR_THRESHOLD = 3.0  # Minimum SNR (dB)
```

### ROI Weights

```python
ROI_WEIGHTS = [0.4, 0.3, 0.3]  # [forehead, left_cheek, right_cheek]
```

### Logging

```python
LOG_LEVEL = 'INFO'  # DEBUG, INFO, WARNING, ERROR, CRITICAL
SAVE_SIGNAL_DATA = False  # Save CSV data
```

## 🐛 Troubleshooting

### Problem: Camera tidak terdeteksi

**Solution:**
- Check camera sudah terhubung dengan benar
- Coba ubah `CAMERA_ID` di `config.py` (misal: 0, 1, 2)
- Pastikan tidak ada aplikasi lain yang menggunakan camera
- Check log file untuk detail error

### Problem: FPS rendah / lag

**Solution:**
- Sistem akan otomatis fallback ke FPS lebih rendah
- Turunkan resolution di `config.py`:
  ```python
  RESOLUTION = (640, 480)
  ```
- Check CPU usage (close aplikasi lain)
- Log akan memberikan warning jika processing < 90% capture rate

### Problem: BPM tidak stabil / tidak akurat

**Solution:**
- Pastikan pencahayaan cukup dan stabil
- Duduk diam, minimalkan gerakan kepala
- Pastikan wajah terdeteksi dengan baik (ROI overlay terlihat)
- Tunggu 30 detik untuk slow window convergence
- Adjust threshold di `config.py`:
  ```python
  SQI_THRESHOLD_LOW = 0.3  # Lebih permisif
  ```

### Problem: "No Face Detected" terus muncul

**Solution:**
- Posisikan wajah di depan camera dengan pencahayaan baik
- Pastikan wajah tidak tertutup (masker, tangan, dll)
- Check camera focus dan brightness
- MediaPipe butuh wajah frontal, hindari angle ekstrem

### Problem: Motion detection terlalu sensitif

**Solution:**
- Adjust threshold di `config.py`:
  ```python
  OPTICAL_FLOW_THRESHOLD = 3.0  # Lebih tinggi = kurang sensitif
  MOTION_GRACE_PERIOD = 5.0  # Grace period lebih lama
  ```

### Problem: Sudden lighting change terus terdeteksi

**Solution:**
- Stabilkan pencahayaan ruangan
- Adjust threshold:
  ```python
  BRIGHTNESS_CHANGE_THRESHOLD = 30  # Lebih tinggi = kurang sensitif
  ```

### Problem: Import error saat run

**Solution:**
```bash
pip install --upgrade opencv-python mediapipe numpy scipy matplotlib
```

## 📊 Interpretasi Output

### Signal Quality Index (SQI)
- **> 0.8**: Excellent - gunakan slow window estimate
- **0.4 - 0.8**: Good - gunakan fast window estimate
- **< 0.4**: Poor - pause estimation

### BPM Display
- **Green value**: Valid BPM estimate
- **"-- BPM"**: Insufficient data atau quality terlalu rendah
- **"HOLD"**: Motion detected, holding last valid value

### ROI Overlay Colors
- **Blue (Forehead)**: Weight 0.4
- **Green (Left Cheek)**: Weight 0.3
- **Red (Right Cheek)**: Weight 0.3

### Status Indicators
- **Motion: STABLE** ✅ - Tidak ada motion
- **Motion: MOTION** ⚠️ - Motion terdeteksi
- **Light: STABLE** ✅ - Pencahayaan stabil
- **Light: CHANGING** ⚠️ - Pencahayaan berubah
- **Face: YES** ✅ - Wajah terdeteksi
- **Face: NO** ❌ - Wajah tidak terdeteksi

## 📁 Struktur Project

```
d:\rPPG Sistem Teknologi Multimedia\
├── main.py                  # Entry point, orchestration
├── config.py                # Configuration parameters
├── utils.py                 # Logging, helpers
├── camera_handler.py        # Adaptive camera initialization
├── face_detector.py         # MediaPipe face detection & ROI
├── lighting_handler.py      # CLAHE, lighting normalization
├── pos_extractor.py         # POS signal extraction
├── motion_detector.py       # Hybrid motion detection
├── signal_processor.py      # Dual-window signal processing
├── visualizer.py            # Matplotlib dashboard
├── requirements.txt         # Python dependencies
├── README.md               # This file
└── logs/                   # Log files (auto-created)
    ├── rppg_session_*.log
    └── signal_data_*.csv
```

## 🔬 Metodologi

### 1. Face Detection
Menggunakan MediaPipe Face Mesh untuk mendapatkan 468 landmark wajah dengan akurasi tinggi.

### 2. ROI Selection
Tiga region dipilih berdasarkan kualitas sinyal rPPG:
- **Forehead**: Area terbesar, signal stable
- **Cheeks**: Signal quality bagus, kurang affected oleh motion

### 3. Skin Segmentation
YCbCr color space filtering untuk isolasi pixel kulit:
- 77 ≤ Cb ≤ 127
- 133 ≤ Cr ≤ 173

### 4. POS Signal Extraction
Algoritma POS:
```
C = RGB normalized (temporal)
S1 = R - G
S2 = R + G - 2B
h = S1 + (std(S1)/std(S2)) * S2
```

### 5. Bandpass Filtering
Butterworth filter orde 4:
- Low cutoff: 0.67 Hz (40 BPM)
- High cutoff: 4.0 Hz (240 BPM)

### 6. BPM Estimation
- **FFT**: Peak detection di frequency domain
- **Time-domain**: `scipy.signal.find_peaks` dengan prominence
- Cross-validation: Agreement < 5 BPM tolerance

## 📚 Referensi

1. **POS Method**: Wang, W., et al. (2016). "Algorithmic Principles of Remote PPG." IEEE Transactions on Biomedical Engineering.

2. **Face Detection**: MediaPipe Face Mesh: https://google.github.io/mediapipe/solutions/face_mesh.html

3. **Optical Flow**: Farneback, G. (2003). "Two-Frame Motion Estimation Based on Polynomial Expansion."

4. **Signal Processing**: Scipy Signal Processing: https://docs.scipy.org/doc/scipy/reference/signal.html

## 👨‍💻 Informasi Pengembang

**Mata Kuliah**: Sistem Teknologi Multimedia  
**Institusi**: Institut Teknologi Sumatera  
**Tahun**: 2025

## 📝 Lisensi

Project ini dibuat untuk keperluan tugas akademik.

---

**Note**: Sistem ini untuk keperluan demonstrasi dan pembelajaran. Tidak untuk digunakan sebagai medical device atau diagnosis medis.
