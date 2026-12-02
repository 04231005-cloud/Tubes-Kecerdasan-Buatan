# MINGGU 15: MAMDANI FUZZY INFERENCE SYSTEM (MODEL E) & PUBLIC DEPLOYMENT

**Mata Kuliah:** Kecerdasan Buatan (`TE2514031`) — Semester Gasal 2026/2027  
**Institusi:** Institut Teknologi Kalimantan (ITK)  
**Dosen Pengampu:** Ir. Muhammad Ridho Dewanto, S.T., M.T.  
**Topik & Dataset:** Human Activity Recognition from Smartphone Sensors ([UCI ID 240](https://archive.ics.uci.edu/dataset/240/human+activity+recognition+using+smartphones))

### Identitas Tim (Kelompok 13)
* **Muhammad Haekal** — *Data Engineer & Pipeline Lead*
* **Ali Rizqi Nurpebrianto** — *GA Optimization Specialist*
* **Teodoro Junior Canoy** — *Deep Learning & PSO Lead*
* **Zuda Ersa Hidayat** — *Fuzzy Logic & Deployment Lead*

---

## 1. Daftar Deliverables Minggu 15

| Berkas | Deskripsi |
| :--- | :--- |
| `W15_Full_System_Draft.docx` | Laporan progres Minggu 15 & Draf Lengkap Laporan Akhir Sistem (desain Mamdani FIS, 27 aturan, contoh inferensi end-to-end, hasil QA, tabel ablation study, dan skenario demo UAS). |
| `W15_Fuzzy_Inference_and_Model_E_Integration.ipynb` | Google Colab notebook *standalone* (otomatis unduh dataset UCI HAR, rekonstruksi Model D, implementasi Mamdani FIS, QA, dan evaluasi Model E). |
| `fuzzy_decision_layer.py` | Modul inti Mamdani FIS (`MamdaniHARFuzzySystem`), pipeline inferensi end-to-end (`ModelEHybridPipeline`), uji QA (coverage, monotonicity, 5 skenario ekstrem), dan generator grafik. |
| `app.py` | Dashboard Streamlit final 8 modul terintegrasi penuh (siap deploy ke Streamlit Community Cloud tanpa dataset mentah 40 MB). |
| `fuzzy_rules_table.csv` | Tabel lengkap 27 aturan inferensi Mamdani beserta rasional keputusan. |
| `fuzzy_evaluation_w15.json` | Hasil evaluasi empiris Model E pada 2.947 sampel *Isolated Test Set* dan jejak inferensi end-to-end. |
| `artifacts/` | Bundel artefak ringan (`model_d_ga_pso_cnn_lstm.pt`, JSON metrik W12–W14, `ga_selected_features.csv`, `sample_test_suite.npz`, `sample_har_test_5samples.csv`, dan plot W12–W14). |
| `plots/` | Visualisasi Mamdani FIS resolusi tinggi (fungsi keanggotaan, control surface, pemisahan confidence, dan progres sistem hibrida). |
| `.streamlit/config.toml` | Konfigurasi tema dan server headless untuk deployment publik. |
| `requirements.txt` | Daftar dependensi kompatibel lokal dan Streamlit Community Cloud. |

---

## 2. Arsitektur Mamdani FIS & Ringkasan Hasil Empiris

Pipeline **Model E** menghubungkan keluaran probabilistik **Model D (250 Fitur GA + PSO Tuned CNN-LSTM)** ke **Mamdani FIS**:
1. **Input FIS (0–100%)**:
   * `Max_Probability`: Probabilitas softmax tertinggi dari Model D (`Low`, `Medium`, `High`).
   * `Probability_Margin`: Selisih probabilitas kelas #1 dan #2 (`Ambiguous`, `Moderate`, `Distinct`).
   * `Kinematic_Consistency`: Keselarasan kelas prediksi (`Static` vs `Dynamic`) dengan energi sinyal akselerasi (`tBodyAccMag-std()` & `fBodyAccMag-mean()`) (`Conflict`, `Transitional`, `Consistent`).
2. **Inference & Defuzzifikasi**:
   * 27 aturan lengkap ($3 \times 3 \times 3$), implikasi **MIN**, agregasi **MAX**, defuzzifikasi **Centroid (CoA)**.
3. **Output FIS & Keputusan Operasional**:
   * `Activity_Confidence` & `State_Confidence` $\rightarrow$ `AUTO-EXECUTE`, `ACCEPT WITH MONITORING`, `VERIFY / RE-CHECK`, atau `HOLD / RE-SAMPLE`.

### Hasil Evaluasi pada Isolated Test Set (2.947 Sampel, 9 Subjek)
* **Latensi Inferensi Model E**: **1.03 ms/sampel** (3.02 detik untuk 2.947 sampel di CPU).
* **Grid Coverage & Konsistensi**: **100.00%** (0 *dead zones* dari 1.331 titik uji) dan **0 pelanggaran monotonisitas**.
* **Pemisahan Confidence (Prediksi Benar vs Salah)**:
  * Mean `Activity_Confidence` pada prediksi benar ($n=2.456$): **77.99%**
  * Mean `Activity_Confidence` pada prediksi salah ($n=491$): **46.45%** (selisih **+31.54%**)
* **Kalibrasi Akurasi Model D per Tier Keputusan Fuzzy**:
  * `AUTO-EXECUTE` ($n=1.740$ / 59.04%): Akurasi riil **96.67%**
  * `ACCEPT WITH MONITORING` ($n=157$ / 5.33%): Akurasi riil **81.53%**
  * `VERIFY / RE-CHECK` ($n=498$ / 16.90%): Akurasi riil **69.08%**
  * `HOLD / RE-SAMPLE` ($n=552$ / 18.73%): Akurasi riil **54.71%**

---

## 3. Cara Menjalankan Lokal & Deploy ke Streamlit Community Cloud

### A. Menjalankan Secara Lokal
```bash
cd W15_Fuzzy_Deployment
pip install -r requirements.txt
python fuzzy_decision_layer.py   # Opsional: jalankan ulang evaluasi FIS & generate plots
streamlit run app.py
```

### B. Langkah Deploy Publik ke Streamlit Community Cloud
1. Pastikan seluruh folder `W15_Fuzzy_Deployment` telah di-push ke GitHub (branch `Minggu-15` atau `main`).
2. Buka [share.streamlit.io](https://share.streamlit.io/) dan login menggunakan akun GitHub.
3. Klik **New app** dan atur:
   * **Repository**: `04231005-cloud/Tubes-Kecerdasan-Buatan`
   * **Branch**: `Minggu-15` (atau `main`)
   * **Main file path**: `W15_Fuzzy_Deployment/app.py`
4. Klik **Deploy!** (tidak memerlukan *Secrets* atau *API token* apa pun).
5. **Uji Akses Publik (Wajib)**: Buka URL `https://<app-name>.streamlit.app` menggunakan jendela **Incognito / Private Browser** tanpa login, lalu verifikasi seluruh 8 tab, tombol acak sampel pada Tab 7, dan fitur upload CSV menggunakan contoh `artifacts/sample_har_test_5samples.csv`.
