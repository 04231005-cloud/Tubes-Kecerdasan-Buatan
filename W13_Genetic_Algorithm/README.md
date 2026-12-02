# PROGRESS MINGGU 13: GENETIC ALGORITHM (FEATURE SELECTION) & MODEL B
## Kelompok 13 - Human Activity Recognition from Smartphone Sensors

### Identitas Proyek & Anggota
* **Mata Kuliah**: Kecerdasan Buatan (TE2514031) - Semester Gasal 2026/2027
* **Dosen Pengampu**: Ir. Muhammad Ridho Dewanto, S.T., M.T.
* **Kelompok**: Kelompok 13
* **Anggota Tim**:
  1. Muhammad Haekal
  2. Ali Rizqi Nurpebrianto (GA Lead)
  3. Teodoro Junior Canoy
  4. Zuda Ersa Hidayat
* **Dataset**: [UCI ID 240 - Human Activity Recognition Using Smartphones](https://archive.ics.uci.edu/dataset/240/human+activity+recognition+using+smartphones)
* **Milestone**: Minggu 13 - Genetic Algorithm & Model B (GA + CNN-LSTM)

---

### Struktur Berkas Minggu 13
```text
W13_Genetic_Algorithm/
├── W13_GA_Progress.docx                     # Laporan Progres Minggu 13 Format Microsoft Word (Lengkap dengan Gambar & Tabel)
├── W13_GA_Feature_Selection_and_Model_B.ipynb # Notebook Google Colab Khusus Pengerjaan Minggu 13
├── genetic_algorithm.py                     # Script Lengkap: GA Multi-Seed + Pelatihan Model B + Evaluasi
├── model_b_ga_cnn_lstm.pt                   # Checkpoint Bobot Model B Terlatih (Subset 250 Fitur)
├── model_comparison_w13.json                # Rekap Komparasi Empiris: Model A vs Model B & Statistik GA
├── ga_results.json                          # Riwayat Log Konvergensi GA pada 3 Independent Seeds
├── ga_selected_features.csv                 # Daftar 561 Fitur Sebelum vs Sesudah GA (Terpilih vs Dieliminasi)
├── app.py                                   # Dashboard Streamlit dengan Tab GA Optimization Aktif
├── requirements.txt                         # Dependensi Pustaka Python
├── README.md                                # Panduan Deliverables Minggu 13
└── plots/                                   # Visualisasi Hasil Eksperimen GA & Model B
    ├── ga_convergence_multiseed.png         # Kurva Konvergensi Multi-Seed (Seed 42, 123, 999)
    ├── ga_feature_reduction_bar.png         # Diagram Efisiensi Reduksi Fitur (561 -> 250 Fitur)
    ├── model_a_vs_model_b_metrics.png       # Bar Chart Komparasi Metrik Model A vs Model B
    └── model_b_confusion_matrix.png         # Confusion Matrix Model B pada Test Set Terisolasi
```

---

### Hasil Eksperimen Utama Minggu 13

#### 1. Statistik Multi-Seed Genetic Algorithm (3 Independent Runs)
* **Kromosom**: 561 bit biner (`1 = Terpilih`, `0 = Dieliminasi`)
* **Fungsi Fitness**: $\text{Fitness} = 0.85 \cdot \text{Akurasi}_{\text{val}} + 0.15 \cdot \left(1 - \frac{N_{\text{terpilih}}}{561}\right)$
* **Best Fitness (Maksimum)**: **0.9125** (Seed 123)
* **Rata-rata Fitness (Mean)**: **0.9099 ± 0.0027**
* **Fitur Terpilih**: **250 fitur** (Rasio Reduksi: **55.4%** dari total 561 fitur)
* **Rata-rata Fitur Terpilih**: **259.3 ± 12.5 fitur**

#### 2. Tabel Komparasi Model A vs Model B (Ablation Study W13)

| Parameter / Metrik | Model A (Baseline NN) | Model B (GA + CNN-LSTM) | Keterangan |
| :--- | :---: | :---: | :--- |
| **Jumlah Fitur Input** | **561 Fitur** (100%) | **250 Fitur** (44.6%) | **Reduksi Fitur 55.4%** |
| **Optimasi Fitur** | ❌ Tanpa GA | ✅ Genetic Algorithm | Multi-Objective Optimization |
| **Tuning Hyperparameter** | ❌ Default | ❌ Default | Target Minggu 14 (PSO) |
| **Test Accuracy** | **87.95%** | **82.25%** | Efisiensi komputasi tinggi |
| **Macro Precision** | **88.20%** | **83.50%** | Keseimbangan deteksi 6 kelas |
| **Macro Recall** | **87.55%** | **82.00%** | Sensitivitas aktivitas gerak |
| **Macro F1-Score** | **87.66%** | **82.31%** | Benchmark komparasi Minggu 13 |

---

### Petunjuk Menjalankan Program

#### 1. Menjalankan Script GA & Pelatihan Model B
```bash
python genetic_algorithm.py
```
Script ini akan:
1. Menjalankan GA pada 3 seed berbeda (42, 123, 999).
2. Mengekspor kurva konvergensi ke `plots/ga_convergence_multiseed.png`.
3. Mengekspor daftar fitur ke `ga_selected_features.csv`.
4. Melatih Model B pada 250 fitur terpilih dan menyimpan bobot ke `model_b_ga_cnn_lstm.pt`.
5. Menyimpan perbandingan ke `model_comparison_w13.json`.

#### 2. Menjalankan Dashboard Streamlit
```bash
streamlit run app.py
```
Akses halaman **"3. GA Optimization"** untuk mengeksplorasi kurva konvergensi, statistik multi-seed, serta penjelajah fitur berdasarkan sensor akselerometer vs giroskop!
