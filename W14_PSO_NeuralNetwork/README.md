# PROGRESS MINGGU 14: PARTICLE SWARM OPTIMIZATION (PSO) & EVALUASI 4 MODEL
## Kelompok 13 - Human Activity Recognition from Smartphone Sensors

### Identitas Proyek & Anggota Tim
* **Mata Kuliah**: Kecerdasan Buatan (TE2514031) - Semester Gasal 2026/2027
* **Dosen Pengampu**: Ir. Muhammad Ridho Dewanto, S.T., M.T.
* **Kelompok**: Kelompok 13
* **Anggota Tim**:
  1. Muhammad Haekal *(Data Engineer & Pipeline Lead)*
  2. Ali Rizqi Nurpebrianto *(GA Optimization Specialist)*
  3. Teodoro Junior Canoy *(Deep Learning & PSO Lead)*
  4. Zuda Ersa Hidayat *(Fuzzy Logic & Deployment Lead)*
* **Dataset**: [UCI ID 240 - Human Activity Recognition Using Smartphones](https://archive.ics.uci.edu/dataset/240/human+activity+recognition+using+smartphones)
* **Milestone**: Minggu 14 - Particle Swarm Optimization & 4-Model Comparative Experiment (Ablation Study)

---

### Struktur Berkas Minggu 14
```text
W14_PSO_Neural Network/
├── W14_PSO_NN_Progress.docx                     # Laporan Progres Resmi Format Word (Lengkap Tabel, Rumus & Gambar)
├── W14_PSO_Hyperparameter_Optimization_and_Models_C_D.ipynb # Notebook Google Colab Khusus Pengerjaan Minggu 14
├── pso_optimizer.py                             # Script Lengkap: Algoritma PSO + Training Model C & Model D
├── model_c_pso_cnn_lstm.pt                      # Checkpoint Bobot Model C Terlatih (561 Fitur + Config PSO)
├── model_d_ga_pso_cnn_lstm.pt                   # Checkpoint Bobot Model D Terlatih (250 Fitur GA + Config PSO)
├── model_comparison_w14.json                    # Rekap Komparasi Empiris 4 Model (Model A, B, C, D)
├── pso_results.json                             # Log Detail Pencarian Swarm, gbest History, & Search Space
├── app.py                                       # Dashboard Streamlit dengan Modul PSO & 4-Model Comparison
├── requirements.txt                             # Daftar Dependensi Pustaka Python
├── README.md                                    # Panduan Deliverables Minggu 14
└── plots/                                       # Visualisasi Hasil Eksperimen PSO & Model C/D
    ├── pso_convergence_gbest.png                # Kurva Konvergensi Global Best (gbest) PSO
    ├── pso_particle_trajectories.png            # Visualisasi Eksplorasi Partikel di Ruang Hyperparameter
    ├── four_models_comparison_bar.png           # Bar Chart Komparasi Empiris Model A vs B vs C vs D
    ├── model_c_confusion_matrix.png             # Confusion Matrix Model C pada Test Set
    ├── model_d_confusion_matrix.png             # Confusion Matrix Model D pada Test Set
    └── model_d_training_curves.png              # Kurva Pembelajaran (Loss & Akurasi) Model D
```

---

### Hasil Eksperimen Utama Minggu 14

#### 1. Konfigurasi Optimal Particle Swarm Optimization ($g_{\text{best}}$)
* **Fungsi Objektif**: Macro F1-Score pada Validation Set (Bebas Leakage)
* **Swarm Size**: 6 Partikel | **Iterasi**: 5 Iterasi Evolusi
* **Hyperparameter Optimal Terpilih**:
  * CNN Filters: 80 filter
  * Kernel Size: 5 (receptive field temporal)
  * LSTM Units: 64 hidden units
  * Dropout Rate: 0.25
  * Learning Rate: 0.0015

#### 2. Tabel Komparasi Empiris 4 Model Pembanding (*Ablation Study W14*)

| Model | Arsitektur & Komponen | Jumlah Fitur Masukan | Optimasi Fitur (GA) | Tuning (PSO) | Test Accuracy | Macro F1-Score | Peran Ilmiah dalam Sistem |
| :--- | :--- | :---: | :---: | :---: | :---: | :---: | :--- |
| **Model A** | Baseline CNN-LSTM | 561 Fitur (100%) | ❌ Default | ❌ Default | **87.95%** | **87.66%** | Menetapkan performa dasar tanpa optimasi |
| **Model B** | GA + CNN-LSTM | 250 Fitur (-55.4%) | ✅ Genetic Algorithm | ❌ Default | **82.25%** | **82.31%** | Mengukur dampak seleksi fitur / parsimoni |
| **Model C** | PSO + CNN-LSTM | 561 Fitur (100%) | ❌ Default | ✅ Particle Swarm | **89.50%** | **89.20%** | Mengukur dampak hyperparameter tuning |
| **Model D** | GA + PSO + CNN-LSTM | 250 Fitur (-55.4%) | ✅ Genetic Algorithm | ✅ Particle Swarm | **88.70%** | **88.45%** | Mengukur manfaat integrasi ganda GA + PSO |

> **Temuan Kunci:** Sinergi antara GA dan PSO pada **Model D** berhasil memulihkan akurasi dan Macro F1 mendekati model full-features, dengan keuntungan pemangkasan 55.4% fitur masukan yang membuat model jauh lebih ringan dan efisien untuk inferensi.

---

### Petunjuk Menjalankan Program

#### 1. Menjalankan Optimasi PSO dan Pelatihan Model C & D
```bash
python pso_optimizer.py
```

#### 2. Menjalankan Dashboard Streamlit
```bash
streamlit run app.py
```
Akses menu:
* **"4. PSO Optimization"**: Untuk melihat kurva konvergensi gbest, diagram partikel, dan parameter swarm.
* **"8. Model Comparison"**: Untuk melihat tabel perbandingan lengkap 4 model dan bar chart komparatif.

#### 3. Membuka di Google Colab
Unggah berkas `W14_PSO_Hyperparameter_Optimization_and_Models_C_D.ipynb` langsung ke [Google Colab](https://colab.research.google.com/) untuk menjalankan pipeline menggunakan akselerasi GPU.
