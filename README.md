# Klasifikasi Motif Batik Nusantara Menggunakan SVM

Proyek ini melakukan ekstraksi fitur dan klasifikasi otomatis 10 motif batik Nusantara menggunakan metode Support Vector Machine (SVM) dengan kombinasi fitur tekstur (GLCM), warna (HSV), dan bentuk (HOG).

## Deskripsi Proyek

Proyek ini mengklasifikasikan motif batik tradisional Indonesia secara otomatis berbasis fitur visual yang diekstrak dari citra. Pendekatan ini menggabungkan tiga jenis fitur untuk menangkap karakteristik tekstur, warna, dan orientasi pola dari setiap motif batik.

## Metodologi

Proses klasifikasi melibatkan beberapa tahap:

1. **Preprocessing** — Citra di-resize ke 224×224 piksel dengan interpolasi Bicubic, kemudian ditingkatkan kontrasnya menggunakan CLAHE (Contrast Limited Adaptive Histogram Equalization) pada channel L di LAB color space
2. **Data Augmentation** — Setiap citra diperbanyak 4× melalui:
   - Flip Horizontal
   - Rotasi 90° searah jarum jam
   - Rotasi 180°
3. **Ekstraksi Fitur** — Tiga jenis fitur diekstrak dari setiap citra:
   - **GLCM (Tekstur)** — Contrast, Homogeneity, Correlation (jarak 1 piksel, 4 sudut: 0°, 45°, 90°, 135°)
   - **HSV (Warna)** — Mean & Std dari channel Hue, Saturation, Value
   - **HOG (Bentuk)** — Histogram of Oriented Gradients (9 orientasi, cell 16×16, block 2×2)
4. **Dimensionality Reduction** — PCA diterapkan pada fitur HOG (6.084 dimensi → 30 komponen)
5. **Normalisasi** — StandardScaler (Z-score normalization) pada seluruh fitur gabungan
6. **Training SVM** — Kernel RBF dengan hyperparameter tuning menggunakan GridSearchCV (5-fold Stratified CV)

## Library yang Digunakan

- `opencv-python (cv2)` — Pemrosesan dan preprocessing citra
- `scikit-image` — Ekstraksi fitur GLCM dan HOG
- `scikit-learn` — SVM, PCA, GridSearchCV, dan evaluasi model
- `pandas` — Manajemen data dan ekspor CSV
- `numpy` — Komputasi numerik
- `matplotlib & seaborn` — Visualisasi data

<!-- ## Struktur File

```
batik-svm-classification/
├── Klasifikasi_Batik_SVM_UTS.ipynb   - Notebook utama dengan seluruh proses
├── dataset/                           - Folder dataset citra batik (per motif)
│   ├── Bali_Merak/
│   ├── DKI_Ondel_Ondel/
│   ├── Jawa_Barat_Megamendung/
│   ├── Kalimantan_Dayak/
│   ├── Lampung_Gajah/
│   ├── Madura_Mataketeran/
│   ├── NTB_Lumbung/
│   ├── Papua_Tifa/
│   ├── Sumatera_Barat_Rumah_Minang/
│   └── Yogyakarta_Parang/
├── result/                            - Folder output hasil
│   ├── Hasil_Ekstraksi_Fitur_Batik.csv
│   └── Classification_Report.csv
└── README.md                          - File dokumentasi
``` -->

## Dataset

Dataset terdiri dari 10 motif batik Nusantara:

| Motif | Asal Daerah |
|-------|-------------|
| Bali Merak | Bali |
| DKI Ondel-Ondel | DKI Jakarta |
| Jawa Barat Megamendung | Jawa Barat |
| Kalimantan Dayak | Kalimantan |
| Lampung Gajah | Lampung |
| Madura Mataketeran | Jawa Timur |
| NTB Lumbung | Nusa Tenggara Barat |
| Papua Tifa | Papua |
| Sumatera Barat Rumah Minang | Sumatera Barat |
| Yogyakarta Parang | Yogyakarta |

- Total citra asli: **320 gambar** (32 gambar/kelas)
- Setelah augmentasi: **1.280 gambar** (128 gambar/kelas)

## Output

Hasil ekstraksi fitur dan evaluasi model disimpan dalam format:

- `Hasil_Ekstraksi_Fitur_Batik.csv` — Seluruh fitur GLCM + HSV per citra
- `Classification_Report.csv` — Laporan performa model per kelas (Precision, Recall, F1-Score)

Kolom pada file ekstraksi fitur:
- `Nama_File` — Nama file citra (termasuk suffix augmentasi)
- `Motif` — Label kelas motif batik
- `Contrast`, `Homogeneity`, `Correlation` — Fitur tekstur GLCM
- `Hue_Mean`, `Hue_Std`, `Sat_Mean`, `Sat_Std`, `Val_Mean`, `Val_Std` — Fitur warna HSV

## Hasil Model

| Parameter | Nilai |
|-----------|-------|
| Kernel | RBF |
| C | 50 |
| Gamma | scale |
| Akurasi Test Set | **81.6%** |
| Akurasi Cross-Validation | **83.5%** |

Kelas dengan performa terbaik: **Kalimantan Dayak** dan **Bali Merak** (F1-Score > 96%)

## Cara Menggunakan

1. Persiapkan dataset citra batik dalam struktur folder per motif
2. Upload dataset ke Google Drive
3. Buka notebook `Klasifikasi_Batik_SVM_UTS.ipynb` di Google Colab
4. Sesuaikan `DATASET_PATH` dan `RESULT_PATH` pada cell konfigurasi
5. Jalankan semua cell secara berurutan
6. Hasil CSV akan tersimpan otomatis di folder `result/`

### Catatan untuk Google Colab

Notebook ini dirancang untuk berjalan di Google Colab dengan Google Drive mounting. Untuk environment lokal, sesuaikan path file dan hapus bagian `drive.mount('/content/drive')`.

## Visualisasi

Notebook menghasilkan beberapa visualisasi:

- Sample gambar per motif batik
- Perbandingan citra sebelum & sesudah preprocessing CLAHE
- Hasil data augmentasi
- Visualisasi fitur HOG pada citra batik
- Heatmap korelasi antar fitur (GLCM + HSV)
- Grafik jumlah komponen PCA vs akurasi
- Confusion Matrix hasil klasifikasi SVM
- F1-Score per kelas motif batik
- Classification Report Heatmap