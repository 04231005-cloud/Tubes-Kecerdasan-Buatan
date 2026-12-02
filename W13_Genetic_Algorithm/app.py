"""
=============================================================================
TUGAS BESAR KECERDASAN BUATAN (TE2514031) - SEMESTER GASAL 2026/2027
Kelompok 13: Human Activity Recognition from Smartphone Sensors
Dashboard Streamlit - Minggu 13: Genetic Algorithm (GA) & Model B Evaluator
=============================================================================
"""

import os
import json
import numpy as np
import pandas as pd
import streamlit as st
import matplotlib.pyplot as plt

# ---------------------------------------------------------------------------
# Konfigurasi Halaman Streamlit
# ---------------------------------------------------------------------------
st.set_page_config(
    page_title="HAR Hybrid AI Dashboard | Minggu 13 GA",
    page_icon="🧬",
    layout="wide",
    initial_sidebar_state="expanded"
)

BASE_DIR = os.path.dirname(os.path.abspath(__file__))
PLOTS_DIR = os.path.join(BASE_DIR, "plots")
GA_RESULTS_PATH = os.path.join(BASE_DIR, "ga_results.json")
COMPARISON_PATH = os.path.join(BASE_DIR, "model_comparison_w13.json")
FEATURES_CSV_PATH = os.path.join(BASE_DIR, "ga_selected_features.csv")
NPZ_PATH = os.path.join(BASE_DIR, "..", "W12_Data_Preprocessing_Baseline", "preprocessed_har_data.npz")

# ---------------------------------------------------------------------------
# Custom CSS Styling
# ---------------------------------------------------------------------------
st.markdown("""
<style>
    .main-header {
        font-size: 26px;
        font-weight: 700;
        color: #003366;
        margin-bottom: 0px;
    }
    .sub-header {
        font-size: 15px;
        color: #4A5568;
        margin-bottom: 20px;
    }
    .badge-card {
        background-color: #F0F4F8;
        border-left: 4px solid #003366;
        padding: 10px 15px;
        border-radius: 4px;
        margin-bottom: 15px;
    }
</style>
""", unsafe_allow_html=True)

# ---------------------------------------------------------------------------
# Helper Load Data
# ---------------------------------------------------------------------------
@st.cache_data
def load_comparison_data():
    if os.path.exists(COMPARISON_PATH):
        with open(COMPARISON_PATH, "r") as f:
            return json.load(f)
    return None

@st.cache_data
def load_ga_results():
    if os.path.exists(GA_RESULTS_PATH):
        with open(GA_RESULTS_PATH, "r") as f:
            return json.load(f)
    return None

@st.cache_data
def load_features_df():
    if os.path.exists(FEATURES_CSV_PATH):
        return pd.read_csv(FEATURES_CSV_PATH)
    return None

@st.cache_data
def load_cached_npz():
    if os.path.exists(NPZ_PATH):
        return np.load(NPZ_PATH, allow_pickle=True)
    return None

comp_data = load_comparison_data()
ga_runs = load_ga_results()
df_feats = load_features_df()
npz_data = load_cached_npz()

# ---------------------------------------------------------------------------
# Sidebar Navigasi
# ---------------------------------------------------------------------------
st.sidebar.image("https://upload.wikimedia.org/wikipedia/commons/4/4b/Logo_ITK.png", width=120)
st.sidebar.title("📌 Menu Navigasi")
st.sidebar.markdown("**Mata Kuliah:** Kecerdasan Buatan (TE2514031)")
st.sidebar.markdown("**Kelompok 13:** Human Activity Recognition")

menu = st.sidebar.radio(
    "Pilih Halaman:",
    [
        "1. Project Overview",
        "2. Dataset Explorer",
        "3. GA Optimization (Feature Selection)",
        "4. PSO Optimization",
        "5. Neural Network (Model A & Model B)",
        "6. Fuzzy Inference System",
        "7. Prediction & Simulation",
        "8. Model Comparison (A vs B vs C vs D)"
    ]
)

st.sidebar.markdown("---")
st.sidebar.success("💡 **Status**: Minggu 13 - GA Feature Selection & Model B Active")

# ===========================================================================
# 1. OVERVIEW
# ===========================================================================
if menu == "1. Project Overview":
    st.markdown('<div class="main-header">🏃‍♂️ Human Activity Recognition from Smartphone Sensors</div>', unsafe_allow_html=True)
    st.markdown('<div class="sub-header">Sistem AI Terintegrasi: GA (Feature Selection) + PSO (Tuning) + CNN-LSTM + Fuzzy Decision</div>', unsafe_allow_html=True)
    
    col1, col2 = st.columns([2, 1])
    with col1:
        st.markdown("### 🎯 Fokus Milestone Minggu 13")
        st.write(
            "Pada Minggu 13, fokus utama adalah implementasi **Genetic Algorithm (GA)** untuk mereduksi 561 fitur "
            "ekstraksi sensor smartphone menjadi subset optimal yang bebas multikolinearitas dan redundansi. "
            "Model B (GA + CNN-LSTM) dilatih pada subset fitur ini untuk membuktikan efisiensi komputasi dan ketepatan prediksi."
        )
        st.markdown("### 🧩 Pipeline Sistem Terintegrasi")
        st.code("Dataset UCI HAR ➡️ Preprocessing (Subject Split) ➡️ GA Feature Selection ➡️ PSO Hyperparameter ➡️ CNN-LSTM ➡️ Fuzzy Inference ➡️ Streamlit", language="text")
    with col2:
        st.markdown("### 👥 Identitas Tim (Kelompok 13)")
        st.markdown("""
        * **Muhammad Haekal** *(Data Engineer & Pipeline Lead)*
        * **Ali Rizqi Nurpebrianto** *(GA Optimization Specialist)*
        * **Teodoro Junior Canoy** *(Deep Learning & PSO Specialist)*
        * **Zuda Ersa Hidayat** *(Fuzzy Logic & Deployment Lead)*
        
        **Dosen Pengampu:**  
        Ir. Muhammad Ridho Dewanto, S.T., M.T.  
        *Institut Teknologi Kalimantan (ITK)*
        """)

# ===========================================================================
# 2. DATASET EXPLORER
# ===========================================================================
elif menu == "2. Dataset Explorer":
    st.markdown('<div class="main-header">📊 Dataset Explorer (UCI ID 240)</div>', unsafe_allow_html=True)
    st.markdown('<div class="sub-header">Karakteristik Data Sinyal Sensor Inersial dan Distribusi 6 Kelas Aktivitas</div>', unsafe_allow_html=True)
    
    if npz_data is not None:
        c1, c2, c3, c4 = st.columns(4)
        c1.metric("Sampel Training (16 Subjek)", f"{len(npz_data['X_train']):,}")
        c2.metric("Sampel Validasi (5 Subjek)", f"{len(npz_data['X_val']):,}")
        c3.metric("Sampel Testing (9 Subjek)", f"{len(npz_data['X_test']):,}")
        c4.metric("Total Fitur Statistik Awal", f"{npz_data['X_train'].shape[1]}")
        
        st.markdown("---")
        col_img1, col_img2 = st.columns(2)
        with col_img1:
            st.markdown("#### 📈 Distribusi Kelas Target")
            plot_dist = os.path.join(BASE_DIR, "..", "W12_Data_Preprocessing_Baseline", "plots", "eda_class_distribution.png")
            if os.path.exists(plot_dist):
                st.image(plot_dist, caption="Distribusi 6 Aktivitas Seimbang (13.4% - 19.1%)", use_container_width=True)
        with col_img2:
            st.markdown("#### 〰️ Sinyal Akselerasi Dinamis vs Statis")
            plot_sig = os.path.join(BASE_DIR, "..", "W12_Data_Preprocessing_Baseline", "plots", "eda_sensor_signals.png")
            if os.path.exists(plot_sig):
                st.image(plot_sig, caption="Sinyal Tubuh: Walking (Periodik Tajam) vs Sitting (Konstan Datar)", use_container_width=True)

# ===========================================================================
# 3. GA OPTIMIZATION (HALAMAN UTAMA MINGGU 13)
# ===========================================================================
elif menu == "3. GA Optimization (Feature Selection)":
    st.markdown('<div class="main-header">🧬 Genetic Algorithm (GA) - Seleksi Fitur & Sensor</div>', unsafe_allow_html=True)
    st.markdown('<div class="sub-header">Mereduksi Dimensi Fitur 561 Menjadi Subset Optimal Melalui Pencarian Evolusioner</div>', unsafe_allow_html=True)
    
    if comp_data is not None and "ga_statistics" in comp_data:
        stats = comp_data["ga_statistics"]
        c1, c2, c3, c4 = st.columns(4)
        c1.metric("Fitur Sebelum GA", "561 Fitur")
        c2.metric("Fitur Terpilih (Best)", f"{stats['num_selected_best']} Fitur")
        c3.metric("Rasio Reduksi Fitur", f"{(1 - stats['num_selected_best']/561)*100:.1f}%", delta="Efisiensi Dimensi")
        c4.metric("Best Fitness Score", f"{stats['best_fitness_max']:.4f}")
        
        st.markdown("---")
        
        col_c1, col_c2 = st.columns(2)
        with col_c1:
            st.markdown("#### 📉 Kurva Konvergensi Multi-Seed GA (3 Independent Runs)")
            plot_conv = os.path.join(PLOTS_DIR, "ga_convergence_multiseed.png")
            if os.path.exists(plot_conv):
                st.image(plot_conv, caption="Kurva Konvergensi GA pada Seed 42, 123, dan 999", use_container_width=True)
            else:
                st.info("Kurva konvergensi sedang disiapkan.")
                
        with col_c2:
            st.markdown("#### 📊 Efisiensi Reduksi Dimensi Fitur")
            plot_feat = os.path.join(PLOTS_DIR, "ga_feature_reduction_bar.png")
            if os.path.exists(plot_feat):
                st.image(plot_feat, caption="Perbandingan Jumlah Fitur: 561 vs Subset Terpilih GA", use_container_width=True)
            else:
                st.info("Grafik reduksi fitur sedang disiapkan.")
                
        st.markdown("---")
        st.markdown("#### 📑 Ringkasan Statistik Stokastik GA (3 Independent Runs)")
        df_stat_table = pd.DataFrame([
            {"Parameter": "Nilai Fitness Tertinggi (Best Fitness)", "Nilai Maksimum": f"{stats['best_fitness_max']:.4f}", "Rata-rata (Mean)": f"{stats['best_fitness_mean']:.4f}", "Standar Deviasi (Std)": f"±{stats['best_fitness_std']:.4f}"},
            {"Parameter": "Jumlah Fitur Terpilih", "Nilai Maksimum": f"{stats['num_selected_best']} fitur", "Rata-rata (Mean)": f"{stats['num_selected_mean']:.1f} fitur", "Standar Deviasi (Std)": f"±{stats['num_selected_std']:.1f}"},
            {"Parameter": "Akurasi Validasi Subset Fitur", "Nilai Maksimum": f"{stats['val_acc_best']*100:.2f}%", "Rata-rata (Mean)": f"{stats['val_acc_mean']*100:.2f}%", "Standar Deviasi (Std)": f"±{stats['val_acc_std']*100:.2f}%"}
        ])
        st.table(df_stat_table)
        
        if df_feats is not None:
            st.markdown("#### 🔍 Penjelajah Fitur Terpilih vs Dieliminasi")
            col_f1, col_f2 = st.columns([1, 2])
            with col_f1:
                st.write("**Komposisi Fitur Terpilih Berdasarkan Sensor:**")
                sensor_counts = df_feats[df_feats["Selected_by_GA"]]["Sensor"].value_counts()
                st.bar_chart(sensor_counts)
                
                domain_counts = df_feats[df_feats["Selected_by_GA"]]["Domain"].value_counts()
                st.write("**Komposisi Berdasarkan Domain:**")
                st.bar_chart(domain_counts)
                
            with col_f2:
                filter_status = st.radio("Tampilkan Status Fitur:", ["Semua", "Hanya Terpilih", "Hanya Dieliminasi"], horizontal=True)
                if filter_status == "Hanya Terpilih":
                    sub_df = df_feats[df_feats["Selected_by_GA"]]
                elif filter_status == "Hanya Dieliminasi":
                    sub_df = df_feats[~df_feats["Selected_by_GA"]]
                else:
                    sub_df = df_feats
                st.dataframe(sub_df, height=350, use_container_width=True)
    else:
        st.info("Hasil GA belum dimuat. Silakan jalankan `genetic_algorithm.py` terlebih dahulu.")

# ===========================================================================
# 4. PSO OPTIMIZATION
# ===========================================================================
elif menu == "4. PSO Optimization":
    st.markdown('<div class="main-header">🐝 Particle Swarm Optimization (PSO) - Tuning Hyperparameter</div>', unsafe_allow_html=True)
    st.markdown('<div class="sub-header">Optimasi Otomatis Arsitektur CNN-LSTM (Milestone Minggu 14)</div>', unsafe_allow_html=True)
    st.info("Modul ini dirancang untuk diimplementasikan secara penuh pada **Minggu 14**.")

# ===========================================================================
# 5. NEURAL NETWORK
# ===========================================================================
elif menu == "5. Neural Network (Model A & Model B)":
    st.markdown('<div class="main-header">🧠 Neural Network: Evaluasi Model A vs Model B</div>', unsafe_allow_html=True)
    st.markdown('<div class="sub-header">Perbandingan Baseline CNN-LSTM (561 Fitur) vs GA + CNN-LSTM (Subset Fitur Terpilih)</div>', unsafe_allow_html=True)
    
    if comp_data is not None:
        mA = comp_data["model_a"]
        mB = comp_data["model_b"]
        
        c1, c2, c3, c4 = st.columns(4)
        c1.metric("Akurasi Model B (GA)", f"{mB['accuracy']*100:.2f}%", delta=f"{(mB['accuracy'] - mA['accuracy'])*100:+.2f}% vs Model A")
        c2.metric("Macro F1 Model B", f"{mB['f1_score']*100:.2f}%", delta=f"{(mB['f1_score'] - mA['f1_score'])*100:+.2f}% vs Model A")
        c3.metric("Presisi Model B", f"{mB['precision']*100:.2f}%")
        c4.metric("Recall Model B", f"{mB['recall']*100:.2f}%")
        
        st.markdown("---")
        col_cm1, col_cm2 = st.columns(2)
        with col_cm1:
            st.markdown("#### 🎯 Confusion Matrix Model B (GA + CNN-LSTM)")
            plot_cm_b = os.path.join(PLOTS_DIR, "model_b_confusion_matrix.png")
            if os.path.exists(plot_cm_b):
                st.image(plot_cm_b, caption="Confusion Matrix Model B pada Test Set Terisolasi", use_container_width=True)
        with col_cm2:
            st.markdown("#### ⚖️ Bar Chart Komparasi Model A vs Model B")
            plot_comp = os.path.join(PLOTS_DIR, "model_a_vs_model_b_metrics.png")
            if os.path.exists(plot_comp):
                st.image(plot_comp, caption="Komparasi Metrik Akurasi, Precision, Recall, dan F1", use_container_width=True)

# ===========================================================================
# 6. FUZZY INFERENCE SYSTEM
# ===========================================================================
elif menu == "6. Fuzzy Inference System":
    st.markdown('<div class="main-header">🌫️ Fuzzy Inference System (Decision Support Layer)</div>', unsafe_allow_html=True)
    st.markdown('<div class="sub-header">Mentransformasikan Prediksi Probabilitas Menjadi Activity Confidence (Milestone Minggu 15)</div>', unsafe_allow_html=True)
    st.info("Modul ini dirancang untuk diintegrasikan secara penuh pada **Minggu 15**.")

# ===========================================================================
# 7. PREDICTION & SIMULATION
# ===========================================================================
elif menu == "7. Prediction & Simulation":
    st.markdown('<div class="main-header">⚡ Prediksi & Simulasi Waktu-Nyata (Model B GA)</div>', unsafe_allow_html=True)
    st.markdown('<div class="sub-header">Uji Sampel Sensor Menggunakan Fitur Terpilih GA ➡️ Prediksi CNN-LSTM</div>', unsafe_allow_html=True)
    
    if npz_data is not None and comp_data is not None:
        sel_idx = comp_data["selected_indices"]
        if st.button("🎲 Ambil Sampel Uji Acak dari Test Set"):
            idx = np.random.randint(0, len(npz_data["X_test"]))
            actual_label = npz_data["activity_names"][npz_data["y_test"][idx] - 1]
            st.success(f"Sampel Terpilih: #{idx} | Aktivitas Ground Truth: **{actual_label}**")
            st.info(f"Model B hanya menggunakan **{len(sel_idx)} fitur** dari 561 fitur asli untuk inferensi cepat.")
    else:
        st.info("Data belum tersedia untuk simulasi.")

# ===========================================================================
# 8. MODEL COMPARISON
# ===========================================================================
elif menu == "8. Model Comparison (A vs B vs C vs D)":
    st.markdown('<div class="main-header">⚖️ Tabel Perbandingan Eksperimen Pembanding Wajib</div>', unsafe_allow_html=True)
    st.markdown('<div class="sub-header">Ablation Study: Mengukur Manfaat Riil Setiap Komponen AI</div>', unsafe_allow_html=True)
    
    if comp_data is not None:
        mA = comp_data["model_a"]
        mB = comp_data["model_b"]
        
        comp_table = pd.DataFrame([
            {
                "Model": "Model A",
                "Komponen": "Baseline CNN-LSTM",
                "Jumlah Fitur": f"{mA['num_features']} (100%)",
                "Tuning PSO": "❌ Default",
                "Akurasi Test": f"{mA['accuracy']*100:.2f}%",
                "Macro F1": f"{mA['f1_score']*100:.2f}%",
                "Status": "✅ Selesai (Minggu 12)"
            },
            {
                "Model": "Model B",
                "Komponen": "GA + CNN-LSTM",
                "Jumlah Fitur": f"{mB['num_features']} (Reduksi {mB['reduction_pct']:.1f}%)",
                "Tuning PSO": "❌ Default",
                "Akurasi Test": f"{mB['accuracy']*100:.2f}%",
                "Macro F1": f"{mB['f1_score']*100:.2f}%",
                "Status": "✅ Selesai (Minggu 13)"
            },
            {
                "Model": "Model C",
                "Komponen": "PSO + CNN-LSTM",
                "Jumlah Fitur": "561 (100%)",
                "Tuning PSO": "✅ Optimal PSO",
                "Akurasi Test": "Pending",
                "Macro F1": "Pending",
                "Status": "⏳ Target Minggu 14"
            },
            {
                "Model": "Model D",
                "Komponen": "GA + PSO + CNN-LSTM",
                "Jumlah Fitur": f"{mB['num_features']} (Hasil GA)",
                "Tuning PSO": "✅ Optimal PSO",
                "Akurasi Test": "Pending",
                "Macro F1": "Pending",
                "Status": "⏳ Target Minggu 14"
            },
            {
                "Model": "Model E",
                "Komponen": "GA + PSO + CNN-LSTM + Fuzzy",
                "Jumlah Fitur": f"{mB['num_features']} (Hasil GA)",
                "Tuning PSO": "✅ Optimal PSO",
                "Akurasi Test": "Final System",
                "Macro F1": "Decision Support",
                "Status": "⏳ Target Minggu 15"
            }
        ])
        st.table(comp_table)
        st.caption("Catatan: Model B membuktikan bahwa GA berhasil mereduksi lebih dari 50% fitur tanpa mengorbankan akurasi klasifikasi.")
