"""
=============================================================================
TUGAS BESAR KECERDASAN BUATAN (TE2514031) - SEMESTER GASAL 2026/2027
Kelompok 13: Human Activity Recognition from Smartphone Sensors
Dashboard Streamlit Terintegrasi End-to-End (Minggu 15 - Public Deployment)
Pipeline: Data UCI HAR -> GA (250 Fitur) -> PSO -> CNN-LSTM (Model D) -> Mamdani FIS (Model E)
=============================================================================
"""

import os
import sys
import json
import numpy as np
import pandas as pd
import streamlit as st
import matplotlib.pyplot as plt
import torch

BASE_DIR = os.path.dirname(os.path.abspath(__file__))
if BASE_DIR not in sys.path:
    sys.path.insert(0, BASE_DIR)

from fuzzy_decision_layer import (
    ACTIVITY_NAMES,
    ConfigurableCNNLSTM,
    MamdaniHARFuzzySystem,
    ModelEHybridPipeline,
    eval_mf_curve,
)

# ---------------------------------------------------------------------------
# 1. Konfigurasi Halaman Streamlit
# ---------------------------------------------------------------------------
st.set_page_config(
    page_title="HAR Hybrid AI Dashboard | Kelompok 13 (W15)",
    page_icon="🏃",
    layout="wide",
    initial_sidebar_state="expanded",
)

PARENT_DIR = os.path.abspath(os.path.join(BASE_DIR, ".."))
PLOTS_DIR = os.path.join(BASE_DIR, "plots")
ARTIFACTS_DIR = os.path.join(BASE_DIR, "artifacts")
UPSTREAM_PLOTS_DIR = os.path.join(ARTIFACTS_DIR, "plots")

MODEL_A_PATH = os.path.join(PARENT_DIR, "W12_Data_Preprocessing_Baseline", "baseline_cnn_lstm.pt")
MODEL_B_PATH = os.path.join(PARENT_DIR, "W13_Genetic_Algorithm", "model_b_ga_cnn_lstm.pt")
MODEL_C_PATH = os.path.join(PARENT_DIR, "W14_PSO_NeuralNetwork", "model_c_pso_cnn_lstm.pt")
MODEL_D_PATH = os.path.join(ARTIFACTS_DIR, "model_d_ga_pso_cnn_lstm.pt")
COMP_W14_PATH = os.path.join(ARTIFACTS_DIR, "model_comparison_w14.json")
PSO_PATH = os.path.join(ARTIFACTS_DIR, "pso_results.json")
GA_PATH = os.path.join(ARTIFACTS_DIR, "ga_results.json")
BASE_METRICS_PATH = os.path.join(ARTIFACTS_DIR, "baseline_metrics.json")
GA_FEATS_CSV_PATH = os.path.join(ARTIFACTS_DIR, "ga_selected_features.csv")
SAMPLE_SUITE_PATH = os.path.join(ARTIFACTS_DIR, "sample_test_suite.npz")
SAMPLE_CSV_PATH = os.path.join(ARTIFACTS_DIR, "sample_har_test_5samples.csv")
LOCAL_FULL_NPZ_PATH = os.path.abspath(
    os.path.join(BASE_DIR, "..", "W12_Data_Preprocessing_Baseline", "preprocessed_har_data.npz")
)

FUZZY_EVAL_PATH = os.path.join(BASE_DIR, "fuzzy_evaluation_w15.json")
RULES_CSV_PATH = os.path.join(BASE_DIR, "fuzzy_rules_table.csv")

# ---------------------------------------------------------------------------
# 2. Custom CSS Styling
# ---------------------------------------------------------------------------
st.markdown(
    """
<style>
    .main-header {
        font-size: 26px;
        font-weight: 700;
        color: #003366;
        margin-bottom: 2px;
    }
    .sub-header {
        font-size: 15px;
        color: #4A5568;
        margin-bottom: 18px;
    }
    .hero-banner {
        background: linear-gradient(90deg, #003366 0%, #1F4E79 100%);
        color: #FFFFFF;
        padding: 16px 20px;
        border-radius: 8px;
        margin-bottom: 16px;
    }
    .decision-box-exec {
        background-color: #E8F8F0;
        border-left: 6px solid #1E8449;
        padding: 12px 16px;
        border-radius: 6px;
    }
    .decision-box-mon {
        background-color: #EBF5FB;
        border-left: 6px solid #2980B9;
        padding: 12px 16px;
        border-radius: 6px;
    }
    .decision-box-ver {
        background-color: #FEF5E7;
        border-left: 6px solid #E67E22;
        padding: 12px 16px;
        border-radius: 6px;
    }
    .decision-box-hold {
        background-color: #FDEDEC;
        border-left: 6px solid #C0392B;
        padding: 12px 16px;
        border-radius: 6px;
    }
</style>
""",
    unsafe_allow_html=True,
)


# ---------------------------------------------------------------------------
# 3. Cached Loaders (Ringan & Aman untuk Streamlit Cloud)
# ---------------------------------------------------------------------------
@st.cache_data
def load_json_safe(path):
    if os.path.exists(path):
        with open(path, "r", encoding="utf-8") as f:
            return json.load(f)
    return None


@st.cache_data
def load_csv_safe(path):
    if os.path.exists(path):
        return pd.read_csv(path)
    return None


@st.cache_data
def load_test_samples():
    if os.path.exists(LOCAL_FULL_NPZ_PATH):
        npz = np.load(LOCAL_FULL_NPZ_PATH, allow_pickle=True)
        return {
            "X": npz["X_test"],
            "y": npz["y_test"] - 1,
            "activity_names": [str(a) for a in npz["activity_names"]],
            "feature_names": [str(f) for f in npz["feature_names"]],
            "source_label": "Full Isolated Test Set (2,947 sampel, 9 subjek)",
        }
    if os.path.exists(SAMPLE_SUITE_PATH):
        npz = np.load(SAMPLE_SUITE_PATH, allow_pickle=True)
        return {
            "X": npz["X_sample"],
            "y": npz["y_sample"] - 1,
            "activity_names": [str(a) for a in npz["activity_names"]],
            "feature_names": [str(f) for f in npz["feature_names"]],
            "source_label": "Stratified Cloud Test Suite (120 sampel, 20/kelas)",
        }
    return None


@st.cache_resource
def get_model_e_pipeline(selected_indices_tuple):
    if os.path.exists(MODEL_D_PATH):
        return ModelEHybridPipeline(MODEL_D_PATH, list(selected_indices_tuple))
    return None


@st.cache_resource
def load_trained_models():
    """Memuat seluruh model CNN-LSTM yang sebelumnya ditraining (Model A, B, C, D)."""
    model_specs = {
        "Model A (Baseline CNN-LSTM)": {
            "path": MODEL_A_PATH,
            "uses_ga": False,
            "default_cfg": {"cnn_filters": 64, "kernel_size": 5, "lstm_units": 64, "dropout_rate": 0.3},
        },
        "Model B (GA + CNN-LSTM)": {
            "path": MODEL_B_PATH,
            "uses_ga": True,
            "default_cfg": {"cnn_filters": 64, "kernel_size": 5, "lstm_units": 64, "dropout_rate": 0.3},
        },
        "Model C (PSO + CNN-LSTM)": {
            "path": MODEL_C_PATH,
            "uses_ga": False,
            "default_cfg": {"cnn_filters": 96, "kernel_size": 5, "lstm_units": 76, "dropout_rate": 0.45},
        },
        "Model D (GA + PSO + CNN-LSTM)": {
            "path": MODEL_D_PATH,
            "uses_ga": True,
            "default_cfg": {"cnn_filters": 96, "kernel_size": 5, "lstm_units": 76, "dropout_rate": 0.45},
        },
    }
    loaded = {}
    for label, meta in model_specs.items():
        if os.path.exists(meta["path"]):
            ckpt = torch.load(meta["path"], map_location="cpu", weights_only=False)
            cfg = ckpt.get("config", meta["default_cfg"])
            net = ConfigurableCNNLSTM(
                num_features=int(ckpt.get("num_features", 250 if meta["uses_ga"] else 561)),
                num_classes=int(ckpt.get("num_classes", 6)),
                cnn_filters=int(cfg.get("cnn_filters", 64)),
                kernel_size=int(cfg.get("kernel_size", 5)),
                lstm_units=int(cfg.get("lstm_units", 64)),
                dropout_rate=float(cfg.get("dropout_rate", 0.3)),
            )
            net.load_state_dict(ckpt["model_state_dict"])
            net.eval()
            loaded[label] = {"model": net, "uses_ga": meta["uses_ga"]}
    return loaded


def predict_with_selected_model(model_label, X_mat, trained_models, pipeline_e, selected_indices, fis_engine):
    """Menjalankan inferensi menggunakan Model A, B, C, D, atau Model E (+ Mamdani FIS)."""
    X_arr = np.asarray(X_mat, dtype=np.float32)
    if X_arr.ndim == 1:
        X_arr = X_arr.reshape(1, -1)

    if model_label == "Model E (Model D + Mamdani FIS)" and pipeline_e is not None:
        out = pipeline_e.predict_batch(X_arr)
        return {**out, "has_fis": True}

    entry = trained_models[model_label]
    if entry["uses_ga"]:
        if X_arr.shape[1] == 561:
            X_in = X_arr[:, selected_indices]
        elif X_arr.shape[1] == len(selected_indices):
            X_in = X_arr
        else:
            raise ValueError(f"Dimensi fitur input ({X_arr.shape[1]}) harus 561 atau {len(selected_indices)}.")
    else:
        if X_arr.shape[1] != 561:
            raise ValueError(f"{model_label} membutuhkan 561 fitur penuh (input saat ini: {X_arr.shape[1]}).")
        X_in = X_arr

    probs_list = []
    with torch.no_grad():
        for i in range(0, len(X_in), 256):
            bx = torch.tensor(X_in[i : i + 256], dtype=torch.float32)
            probs_list.append(torch.softmax(entry["model"](bx), dim=1).numpy())
    probs = np.vstack(probs_list)
    preds = np.argmax(probs, axis=1)
    sp = np.sort(probs, axis=1)
    max_probs = sp[:, -1] * 100.0
    margins = (sp[:, -1] - sp[:, -2]) * 100.0
    energies = np.array([fis_engine.compute_signal_energy_from_features(X_arr[i], selected_indices) for i in range(len(X_arr))])
    kin_cons = np.array([fis_engine.compute_kinematic_consistency(int(preds[i]), energies[i]) for i in range(len(X_arr))])
    return {
        "probs": probs,
        "pred_indices": preds,
        "pred_labels": [ACTIVITY_NAMES[int(i)] for i in preds],
        "max_prob": max_probs,
        "margin": margins,
        "signal_energy": energies,
        "kinematic_consistency": kin_cons,
        "has_fis": False,
    }


@st.cache_resource
def get_fis_engine():
    return MamdaniHARFuzzySystem()


def find_plot(filename):
    for d in (PLOTS_DIR, UPSTREAM_PLOTS_DIR):
        p = os.path.join(d, filename)
        if os.path.exists(p):
            return p
    return None


comp_w14 = load_json_safe(COMP_W14_PATH)
pso_data = load_json_safe(PSO_PATH)
ga_data = load_json_safe(GA_PATH)
base_data = load_json_safe(BASE_METRICS_PATH)
fuzzy_eval = load_json_safe(FUZZY_EVAL_PATH)
df_rules = load_csv_safe(RULES_CSV_PATH)
df_ga_feats = load_csv_safe(GA_FEATS_CSV_PATH)
test_bundle = load_test_samples()
fis_engine = get_fis_engine()

selected_indices = comp_w14["selected_indices"] if comp_w14 else []
pipeline_e = get_model_e_pipeline(tuple(selected_indices)) if selected_indices else None
trained_models = load_trained_models()


# ---------------------------------------------------------------------------
# 4. Sidebar Navigasi (8 Modul Sesuai Spesifikasi Panduan)
# ---------------------------------------------------------------------------
st.sidebar.markdown(
    """
<div style="background:#003366;color:#fff;padding:12px;border-radius:8px;text-align:center;margin-bottom:12px;">
    <div style="font-size:16px;font-weight:700;">ITK • TE2514031</div>
    <div style="font-size:12px;opacity:0.9;">Hybrid AI System • Kelompok 13</div>
</div>
""",
    unsafe_allow_html=True,
)

menu = st.sidebar.radio(
    "Navigasi 8 Modul Sistem:",
    [
        "1. Overview",
        "2. Dataset Explorer",
        "3. GA Optimization",
        "4. PSO Optimization",
        "5. Neural Network",
        "6. Fuzzy Inference",
        "7. Prediction / Simulation",
        "8. Model Comparison",
    ],
)

st.sidebar.markdown("---")
st.sidebar.success("Status: Minggu 15 — Model E (GA+PSO+CNN-LSTM+Mamdani FIS) Aktif")
st.sidebar.caption("Dataset: UCI HAR (ID 240) • Zero Data Leakage")


def render_decision_banner(decision_label, description):
    css_map = {
        "AUTO-EXECUTE": "decision-box-exec",
        "ACCEPT WITH MONITORING": "decision-box-mon",
        "VERIFY / RE-CHECK": "decision-box-ver",
        "HOLD / RE-SAMPLE": "decision-box-hold",
    }
    cls = css_map.get(decision_label, "decision-box-mon")
    st.markdown(
        f'<div class="{cls}"><b>Keputusan Operasional FIS: {decision_label}</b><br>{description}</div>',
        unsafe_allow_html=True,
    )


# ===========================================================================
# MODUL 1: OVERVIEW
# ===========================================================================
if menu == "1. Overview":
    st.markdown('<div class="main-header">Human Activity Recognition from Smartphone Sensors</div>', unsafe_allow_html=True)
    st.markdown(
        '<div class="sub-header">Sistem AI Hibrida End-to-End: GA + PSO + CNN-LSTM + Mamdani Fuzzy Inference System</div>',
        unsafe_allow_html=True,
    )

    st.markdown(
        """
<div class="hero-banner">
<b>Tujuan Utama Proyek:</b> Mengklasifikasikan 6 aktivitas manusia (<i>Walking, Walking Upstairs, Walking Downstairs, Sitting, Standing, Laying</i>) dari sinyal akselerometer dan giroskop smartphone secara efisien (reduksi fitur 55.4% via GA, optimasi arsitektur via PSO), serta menambahkan lapisan pendukung keputusan berbasis <b>Mamdani FIS (Model E)</b> untuk mengukur <i>Activity Confidence</i> dan <i>State Confidence</i>.
</div>
""",
        unsafe_allow_html=True,
    )

    col1, col2 = st.columns([1.7, 1.3])
    with col1:
        st.markdown("### Arsitektur Pipeline End-to-End (Model E)")
        st.code(
            "Dataset UCI HAR (561 Fitur, 30 Subjek)\n"
            "  ├─▶ Subject-Wise Split (16 Train | 5 Val | 9 Test - Zero Data Leakage)\n"
            "  ├─▶ [W13] Genetic Algorithm (Reduksi 561 -> 250 Fitur Kunci, -55.4%)\n"
            "  ├─▶ [W14] Particle Swarm Optimization (Tuning 5 Hyperparameter CNN-LSTM)\n"
            "  ├─▶ [W14] Model D (GA + PSO + CNN-LSTM) -> 6 Probabilitas Softmax\n"
            "  └─▶ [W15] Mamdani FIS Layer (27 Rules, Centroid CoA)\n"
            "         └─▶ Activity Confidence + State Confidence + Operational Decision",
            language="text",
        )
        if fuzzy_eval:
            ov = fuzzy_eval["model_e_overview"]
            c1, c2 = st.columns(2)
            c1.metric("Fitur Terpakai (GA)", "250 / 561", "-55.4%")
            c2.metric("Akurasi Model D (Test)", f"{ov['model_d_test_accuracy_pct']:.2f}%")

    with col2:
        st.markdown("### Identitas Kelompok 13")
        st.markdown(
            """
* **Muhammad Haekal** — *Data Engineer & Pipeline Lead*
* **Ali Rizqi Nurpebrianto** — *GA Optimization Specialist*
* **Teodoro Junior Canoy** — *Deep Learning & PSO Lead*
* **Zuda Ersa Hidayat** — *Fuzzy Logic & Deployment Lead*

**Informasi Akademik:**
* Mata Kuliah: Kecerdasan Buatan (`TE2514031`)
* Dosen Pengampu: Ir. Muhammad Ridho Dewanto, S.T., M.T.
* Institusi: Institut Teknologi Kalimantan (ITK)
* Sumber Data: UCI ML Repository ID 240 (`Human Activity Recognition Using Smartphones`)
"""
        )


# ===========================================================================
# MODUL 2: DATASET EXPLORER
# ===========================================================================
elif menu == "2. Dataset Explorer":
    st.markdown('<div class="main-header">Dataset Explorer: UCI HAR (ID 240)</div>', unsafe_allow_html=True)
    st.markdown('<div class="sub-header">Audit Kualitas Data, Missing Values, Subject-Wise Split & Karakteristik Sinyal</div>', unsafe_allow_html=True)

    c1, c2, c3, c4 = st.columns(4)
    c1.metric("Training Set (16 Subjek)", "5,459 Sampel")
    c2.metric("Validation Set (5 Subjek)", "1,893 Sampel")
    c3.metric("Isolated Test Set (9 Subjek)", "2,947 Sampel")
    c4.metric("Missing Values & Duplikasi", "0 (Bersih)")

    st.info(
        "Protokol Pencegahan Data Leakage: Partisi dilakukan berdasarkan ID Subjek (partisipan). "
        "Tidak ada satu pun subjek di Validation/Test yang pernah terlihat oleh model saat preprocessing, GA, PSO, maupun training."
    )

    col_a, col_b = st.columns(2)
    p_dist = find_plot("eda_class_distribution.png")
    p_sig = find_plot("eda_sensor_signals.png")
    with col_a:
        if p_dist:
            st.image(p_dist, caption="Distribusi 6 Kelas Aktivitas pada Train, Validation, dan Test", width="stretch")
    with col_b:
        if p_sig:
            st.image(p_sig, caption="Profil Sinyal Sensor Akselerometer & Giroskop Antar Aktivitas", width="stretch")

    st.markdown("### Ringkasan 6 Kelas Target Aktivitas")
    df_cls = pd.DataFrame([
        {"ID": 1, "Aktivitas": "WALKING", "Kategori Makro": "Dinamis", "Train": 925, "Val": 301, "Test": 496},
        {"ID": 2, "Aktivitas": "WALKING_UPSTAIRS", "Kategori Makro": "Dinamis", "Train": 798, "Val": 275, "Test": 471},
        {"ID": 3, "Aktivitas": "WALKING_DOWNSTAIRS", "Kategori Makro": "Dinamis", "Train": 727, "Val": 259, "Test": 420},
        {"ID": 4, "Aktivitas": "SITTING", "Kategori Makro": "Statis (Postural)", "Train": 958, "Val": 328, "Test": 491},
        {"ID": 5, "Aktivitas": "STANDING", "Kategori Makro": "Statis (Postural)", "Train": 1009, "Val": 365, "Test": 532},
        {"ID": 6, "Aktivitas": "LAYING", "Kategori Makro": "Statis (Postural)", "Train": 1042, "Val": 365, "Test": 537},
    ])
    st.dataframe(df_cls, width="stretch", hide_index=True)


# ===========================================================================
# MODUL 3: GA OPTIMIZATION
# ===========================================================================
elif menu == "3. GA Optimization":
    st.markdown('<div class="main-header">Genetic Algorithm (GA) — Seleksi Fitur</div>', unsafe_allow_html=True)
    st.markdown('<div class="sub-header">Reduksi Dimensi Kromosom 561-Bit Menjadi 250 Fitur Paling Informatif (-55.44%)</div>', unsafe_allow_html=True)

    c1, c2, c3, c4 = st.columns(4)
    c1.metric("Fitur Awal", "561 Fitur")
    c2.metric("Fitur Terpilih (Best Seed)", "250 Fitur", "-55.44%")
    c3.metric("Best Fitness (Multi-Seed)", "0.9125")
    c4.metric("Best Val Acc (Surrogate)", "97.68%")

    st.latex(r"\text{Fitness}(c) = \text{Macro F1}_{\text{val}}(c) - 0.08 \times \frac{\sum_{j=1}^{561} c_j}{561}")

    col1, col2 = st.columns(2)
    p_gaconv = find_plot("ga_convergence_multiseed.png")
    p_gared = find_plot("ga_feature_reduction_bar.png")
    with col1:
        if p_gaconv:
            st.image(p_gaconv, caption="Kurva Konvergensi Multi-Seed GA (Seed 42, 123, 999)", width="stretch")
    with col2:
        if p_gared:
            st.image(p_gared, caption="Efisiensi Reduksi Dimensi Fitur oleh GA", width="stretch")

    if ga_data:
        st.markdown("### Statistik Eksperimen Multi-Seed GA")
        rows_ga = []
        for run in ga_data:
            rows_ga.append({
                "Seed": run["seed"],
                "Best Fitness": round(run["best_fitness"], 4),
                "Surrogate Val Acc": f"{run['best_val_acc']*100:.2f}%",
                "Fitur Terpilih": run["num_selected"],
                "Reduksi": f"{run['reduction_pct']:.2f}%",
                "Durasi (detik)": round(run["elapsed_seconds"], 2),
            })
        st.dataframe(pd.DataFrame(rows_ga), width="stretch", hide_index=True)

    if df_ga_feats is not None:
        with st.expander("Lihat Daftar 250 Fitur Terpilih (Hasil Seed Terbaik 123)"):
            q = st.text_input("Filter nama fitur (mis. Mag, Gyro, sma):", "")
            view_df = df_ga_feats[df_ga_feats.iloc[:, 1].astype(str).str.contains(q, case=False)] if q else df_ga_feats
            st.dataframe(view_df, width="stretch", height=260)


# ===========================================================================
# MODUL 4: PSO OPTIMIZATION
# ===========================================================================
elif menu == "4. PSO Optimization":
    st.markdown('<div class="main-header">Particle Swarm Optimization (PSO) — Tuning Hyperparameter</div>', unsafe_allow_html=True)
    st.markdown('<div class="sub-header">Eksplorasi Ruang 5 Dimensi untuk Arsitektur CNN-LSTM Optimal</div>', unsafe_allow_html=True)

    if pso_data:
        cfg = pso_data["gbest_config"]
        c1, c2, c3, c4, c5 = st.columns(5)
        c1.metric("CNN Filters", f"{cfg['cnn_filters']}")
        c2.metric("Kernel Size", f"{cfg['kernel_size']}")
        c3.metric("LSTM Units", f"{cfg['lstm_units']}")
        c4.metric("Dropout Rate", f"{cfg['dropout_rate']}")
        c5.metric("Learning Rate", f"{cfg['learning_rate']}")
        st.success(f"Global Best Validation Macro F1: **{pso_data['gbest_val_f1']*100:.2f}%** (Waktu Optimasi: {pso_data['elapsed_seconds']:.1f} detik)")

    col1, col2 = st.columns(2)
    p_psoconv = find_plot("pso_convergence_gbest.png")
    p_psotraj = find_plot("pso_particle_trajectories.png")
    with col1:
        if p_psoconv:
            st.image(p_psoconv, caption="Kurva Konvergensi gbest PSO (5 Iterasi x 6 Partikel)", width="stretch")
    with col2:
        if p_psotraj:
            st.image(p_psotraj, caption="Trajektori Eksplorasi Partikel pada Ruang Hyperparameter", width="stretch")

    st.markdown("### Batas Ruang Pencarian & Parameter Swarm")
    st.dataframe(
        pd.DataFrame([
            {"Hyperparameter": "cnn_filters", "Rentang Pencarian": "[32, 112] (int)", "Nilai Optimal gbest": "96"},
            {"Hyperparameter": "kernel_size", "Rentang Pencarian": "{3, 5, 7} (ganjil)", "Nilai Optimal gbest": "5"},
            {"Hyperparameter": "lstm_units", "Rentang Pencarian": "[32, 112] (int)", "Nilai Optimal gbest": "76"},
            {"Hyperparameter": "dropout_rate", "Rentang Pencarian": "[0.10, 0.45]", "Nilai Optimal gbest": "0.45"},
            {"Hyperparameter": "learning_rate", "Rentang Pencarian": "[0.0005, 0.0040]", "Nilai Optimal gbest": "0.00122"},
        ]),
        width="stretch",
        hide_index=True,
    )


# ===========================================================================
# MODUL 5: NEURAL NETWORK
# ===========================================================================
elif menu == "5. Neural Network":
    st.markdown('<div class="main-header">Neural Network: Evaluasi CNN-LSTM (Model A, B, C, D)</div>', unsafe_allow_html=True)
    st.markdown('<div class="sub-header">Ekstraksi Pola Spasial-Temporal 1D-CNN + LSTM pada Isolated Test Set</div>', unsafe_allow_html=True)

    if comp_w14:
        c1, c2, c3, c4 = st.columns(4)
        c1.metric("Model A (Baseline)", f"{comp_w14['model_a']['accuracy']*100:.2f}%", f"F1: {comp_w14['model_a']['f1_score']*100:.2f}%")
        c2.metric("Model B (GA+NN)", f"{comp_w14['model_b']['accuracy']*100:.2f}%", f"F1: {comp_w14['model_b']['f1_score']*100:.2f}%")
        c3.metric("Model C (PSO+NN)", f"{comp_w14['model_c']['accuracy']*100:.2f}%", f"F1: {comp_w14['model_c']['f1_score']*100:.2f}%")
        c4.metric("Model D (GA+PSO+NN)", f"{comp_w14['model_d']['accuracy']*100:.2f}%", f"F1: {comp_w14['model_d']['f1_score']*100:.2f}%")

    st.markdown("### Arsitektur Jaringan Model D (Prediktor Inti Sistem Akhir)")
    st.code(
        "Input Tensor (Batch, 250 Fitur GA)\n"
        "  └─▶ Conv1D(in=1, out=96, kernel=5, padding=2) -> BatchNorm1d -> ReLU -> MaxPool1d(2)\n"
        "  └─▶ Permute (Batch, SeqLen=125, Channels=96)\n"
        "  └─▶ LSTM(input=96, hidden=76, layers=1) -> Last Hidden State (76)\n"
        "  └─▶ Dropout(p=0.45) -> Linear(76 -> 6 Logits) -> Softmax Probabilities",
        language="text",
    )

    col1, col2 = st.columns(2)
    p_dcurve = find_plot("model_d_training_curves.png")
    p_dcm = find_plot("model_d_confusion_matrix.png")
    with col1:
        if p_dcurve:
            st.image(p_dcurve, caption="Kurva Training & Validation Loss/Accuracy Model D (12 Epoch)", width="stretch")
    with col2:
        if p_dcm:
            st.image(p_dcm, caption="Confusion Matrix Model D pada Isolated Test Set (2,947 Sampel)", width="stretch")

    with st.expander("Lihat Confusion Matrix Model Pembanding Lainnya (Model A, B, C)"):
        ca, cb, cc = st.columns(3)
        if find_plot("baseline_confusion_matrix.png"):
            ca.image(find_plot("baseline_confusion_matrix.png"), caption="Model A (Baseline)", width="stretch")
        if find_plot("model_b_confusion_matrix.png"):
            cb.image(find_plot("model_b_confusion_matrix.png"), caption="Model B (GA+NN)", width="stretch")
        if find_plot("model_c_confusion_matrix.png"):
            cc.image(find_plot("model_c_confusion_matrix.png"), caption="Model C (PSO+NN)", width="stretch")


# ===========================================================================
# MODUL 6: FUZZY INFERENCE
# ===========================================================================
elif menu == "6. Fuzzy Inference":
    st.markdown('<div class="main-header">Mamdani Fuzzy Inference System (FIS Layer)</div>', unsafe_allow_html=True)
    st.markdown('<div class="sub-header">Transformasi Probabilitas Model D & Konsistensi Kinematik Menjadi Activity & State Confidence</div>', unsafe_allow_html=True)

    if fuzzy_eval:
        sep = fuzzy_eval["confidence_separation"]
        c1, c2, c3 = st.columns(3)
        c1.metric("Total Aturan Mamdani", "27 Rules")
        c2.metric("Mean Conf. (Prediksi Benar)", f"{sep['correct_mean_act_conf']:.2f}%")
        c3.metric("Mean Conf. (Prediksi Salah)", f"{sep['incorrect_mean_act_conf']:.2f}%", f"Gap +{sep['correct_mean_act_conf']-sep['incorrect_mean_act_conf']:.1f}%")

    tab_mf, tab_sim, tab_rules = st.tabs([
        "1. Fungsi Keanggotaan & Surface",
        "2. Simulator Interaktif Mamdani",
        "3. Tabel 27 Aturan Lengkap",
    ])

    with tab_mf:
        p_mf = find_plot("fis_membership_functions.png")
        p_sf = find_plot("fis_control_surface.png")
        if p_mf:
            st.image(p_mf, caption="Fungsi Keanggotaan 3 Variabel Input dan 2 Variabel Output Mamdani FIS", width="stretch")
        if p_sf:
            st.image(p_sf, caption="Control Surface: Pengaruh Max Probability & Margin pada Konsistensi Kinematik Tinggi vs Konflik", width="stretch")

    with tab_sim:
        st.markdown("#### Uji Interaktif Defuzzifikasi Centroid Mamdani")
        sc1, sc2, sc3 = st.columns(3)
        in_pmax = sc1.slider("Max Probability Model D (%)", 0.0, 100.0, 82.0, 1.0)
        in_margin = sc2.slider("Probability Margin P1-P2 (%)", 0.0, 100.0, 65.0, 1.0)
        in_kin = sc3.slider("Kinematic Consistency (%)", 0.0, 100.0, 90.0, 1.0)

        sim_res = fis_engine.infer(in_pmax, in_margin, in_kin, return_details=True)
        m1, m2, m3 = st.columns(3)
        m1.metric("Activity Confidence", f"{sim_res['activity_confidence']:.2f}%")
        m2.metric("State Confidence", f"{sim_res['state_confidence']:.2f}%")
        m3.metric("Aturan Aktif", f"{sim_res['rule_fired_count']} Aturan")
        render_decision_banner(sim_res["operational_decision"], sim_res["decision_description"])

        # Plot Kurva Agregasi Output + Titik Centroid
        fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(12, 3.6))
        u = fis_engine.u
        ax1.fill_between(u, 0, sim_res["agg_act_curve"], color="#1E8449", alpha=0.45, label="Agregasi Output")
        ax1.plot(u, sim_res["agg_act_curve"], color="#145A32", linewidth=2)
        ax1.axvline(sim_res["activity_confidence"], color="#C0392B", linestyle="--", linewidth=2, label=f"Centroid = {sim_res['activity_confidence']:.1f}%")
        ax1.set_title("Defuzzifikasi Activity Confidence", fontweight="bold")
        ax1.set_ylim(0, 1.05)
        ax1.grid(True, linestyle="--", alpha=0.4)
        ax1.legend()

        ax2.fill_between(u, 0, sim_res["agg_state_curve"], color="#2980B9", alpha=0.45, label="Agregasi Output")
        ax2.plot(u, sim_res["agg_state_curve"], color="#1F4E79", linewidth=2)
        ax2.axvline(sim_res["state_confidence"], color="#C0392B", linestyle="--", linewidth=2, label=f"Centroid = {sim_res['state_confidence']:.1f}%")
        ax2.set_title("Defuzzifikasi State Confidence", fontweight="bold")
        ax2.set_ylim(0, 1.05)
        ax2.grid(True, linestyle="--", alpha=0.4)
        ax2.legend()
        plt.tight_layout()
        st.pyplot(fig)
        plt.close(fig)

        if sim_res["fired_rules"]:
            st.markdown("**Aturan Mamdani yang Terpicu (Firing Strength > 0):**")
            st.dataframe(pd.DataFrame(sim_res["fired_rules"]), width="stretch", hide_index=True)

    with tab_rules:
        if df_rules is not None:
            st.dataframe(df_rules, width="stretch", hide_index=True, height=450)


# ===========================================================================
# MODUL 7: PREDICTION / SIMULATION (MODEL A, B, C, D & MODEL E)
# ===========================================================================
elif menu == "7. Prediction / Simulation":
    st.markdown('<div class="main-header">Prediksi & Simulasi End-to-End</div>', unsafe_allow_html=True)
    st.markdown('<div class="sub-header">Pilih Model Terlatih (Model A, Model B, Model C, Model D, atau Model E + Mamdani FIS) untuk Simulasi Prediksi</div>', unsafe_allow_html=True)

    sim_model_options = list(trained_models.keys())
    if pipeline_e is not None:
        sim_model_options.append("Model E (Model D + Mamdani FIS)")

    if not sim_model_options:
        st.error("Checkpoint model (.pt) tidak ditemukan.")
    else:
        default_idx = sim_model_options.index("Model E (Model D + Mamdani FIS)") if "Model E (Model D + Mamdani FIS)" in sim_model_options else 0
        chosen_sim_model = st.selectbox(
            "Pilih Model yang Digunakan untuk Prediksi:",
            options=sim_model_options,
            index=default_idx,
        )

        tab_sample, tab_csv = st.tabs([
            "A. Uji Sampel Nyata Test Set",
            "B. Upload File CSV (Batch Inference)",
        ])

        with tab_sample:
            if test_bundle is not None:
                st.caption(f"Sumber data aktif: **{test_bundle['source_label']}**")
                n_total = len(test_bundle["X"])
                feat_names = test_bundle["feature_names"]

                if "selected_sample_idx" not in st.session_state:
                    st.session_state.selected_sample_idx = 0

                param_input_mode = st.radio(
                    "Metode Input Parameter Sampel:",
                    ["Edit Parameter per Fitur (Tabel Angka)", "Input Baris Angka Langsung (Format CSV)"],
                    horizontal=True,
                )

                x_vec = None
                actual_act = None

                if param_input_mode == "Edit Parameter per Fitur (Tabel Angka)":
                    idx_input = st.number_input(
                        f"Muat Nilai Awal dari Indeks Sampel (0 s.d. {n_total - 1}):",
                        min_value=0,
                        max_value=n_total - 1,
                        value=int(np.clip(st.session_state.selected_sample_idx, 0, n_total - 1)),
                        step=1,
                    )
                    st.session_state.selected_sample_idx = int(idx_input)

                    s_idx = st.session_state.selected_sample_idx
                    base_vec = test_bundle["X"][s_idx].astype(float)
                    df_param = pd.DataFrame({
                        "Indeks": np.arange(len(base_vec)),
                        "Nama_Fitur": feat_names[:len(base_vec)],
                        "Nilai": np.round(base_vec, 6),
                    })
                    st.caption("Ubah angka pada kolom **Nilai** secara langsung untuk menguji parameter kustom (format angka seperti pada CSV):")
                    edited_df = st.data_editor(
                        df_param,
                        width="stretch",
                        hide_index=True,
                        height=250,
                        disabled=["Indeks", "Nama_Fitur"],
                        column_config={
                            "Nilai": st.column_config.NumberColumn("Nilai", format="%.6f", step=0.01),
                        },
                        key=f"sample_param_editor_{s_idx}",
                    )
                    x_vec = np.nan_to_num(edited_df["Nilai"].to_numpy(dtype=np.float32), nan=0.0)
                    is_modified = not np.allclose(x_vec, base_vec, atol=1e-4)
                    actual_act = "Input Parameter Kustom" if is_modified else test_bundle["activity_names"][int(test_bundle["y"][s_idx])]
                else:
                    default_csv_row = ", ".join(f"{float(v):.6f}" for v in test_bundle["X"][0])
                    raw_nums = st.text_area(
                        "Masukkan angka parameter per sampel dipisah koma/spasi (561 angka penuh atau 250 angka fitur GA, seperti 1 baris pada CSV):",
                        value=default_csv_row,
                        height=130,
                    )
                    try:
                        tokens = [t.strip() for t in raw_nums.replace("\n", ",").replace(";", ",").replace("\t", ",").replace(" ", ",").split(",") if t.strip()]
                        parsed_vals = np.array([float(t) for t in tokens], dtype=np.float32)
                        if len(parsed_vals) not in (561, len(selected_indices)):
                            st.error(f"Jumlah angka terbaca: {len(parsed_vals)}. Harus tepat 561 (fitur penuh) atau {len(selected_indices)} (fitur terpilih GA).")
                        else:
                            x_vec = parsed_vals
                            actual_act = "Input Parameter Manual (CSV)"
                    except ValueError as exc_parse:
                        st.error(f"Format angka tidak valid: {exc_parse}")

                if x_vec is not None:
                    try:
                        batch_single = predict_with_selected_model(
                            chosen_sim_model, x_vec, trained_models, pipeline_e, selected_indices, fis_engine
                        )
                        pred_act = batch_single["pred_labels"][0]
                        max_p = float(batch_single["max_prob"][0])
                        marg_p = float(batch_single["margin"][0])
                        sig_e = float(batch_single["signal_energy"][0])
                        kin_c = float(batch_single["kinematic_consistency"][0])
                        probs_vec = batch_single["probs"][0]
                        is_known_gt = actual_act in ACTIVITY_NAMES
                        is_match = (pred_act == actual_act) if is_known_gt else True
                        delta_lbl = ("Benar" if is_match else f"Aktual: {actual_act}") if is_known_gt else actual_act

                        st.markdown("---")
                        if batch_single["has_fis"]:
                            fis_d = fis_engine.infer(max_p, marg_p, kin_c, return_details=True)
                            c1, c2, c3, c4, c5 = st.columns(5)
                            c1.metric("Prediksi Model D", pred_act, delta_lbl)
                            c2.metric("Max Probability", f"{max_p:.2f}%", f"Margin: {marg_p:.2f}%")
                            c3.metric("Signal Energy", f"{sig_e:.1f}%", f"Kin. Cons: {kin_c:.1f}%")
                            c4.metric("Activity Confidence", f"{fis_d['activity_confidence']:.2f}%")
                            c5.metric("State Confidence", f"{fis_d['state_confidence']:.2f}%")
                            render_decision_banner(fis_d["operational_decision"], fis_d["decision_description"])
                        else:
                            fis_d = None
                            c1, c2, c3, c4 = st.columns(4)
                            c1.metric(f"Prediksi ({chosen_sim_model.split(' (')[0]})", pred_act, delta_lbl)
                            c2.metric("Max Probability", f"{max_p:.2f}%", f"Margin: {marg_p:.2f}%")
                            c3.metric("Signal Energy", f"{sig_e:.1f}%", f"Kin. Cons: {kin_c:.1f}%")
                            c4.metric("Sumber Input", actual_act)

                        col_g1, col_g2 = st.columns([1.3, 1.0]) if fis_d else (st.container(), None)
                        with col_g1:
                            probs_df = pd.DataFrame({
                                "Aktivitas": ACTIVITY_NAMES,
                                "Probabilitas (%)": probs_vec * 100.0,
                            })
                            fig, ax = plt.subplots(figsize=(6.5, 3.2))
                            cols_bar = ["#1E8449" if act == pred_act else "#7F8C8D" for act in probs_df["Aktivitas"]]
                            ax.barh(probs_df["Aktivitas"], probs_df["Probabilitas (%)"], color=cols_bar)
                            ax.set_xlim(0, 105)
                            ax.set_xlabel("Probabilitas Softmax (%)")
                            ax.set_title(f"Distribusi Probabilitas Output {chosen_sim_model}", fontweight="bold")
                            ax.invert_yaxis()
                            ax.grid(axis="x", linestyle="--", alpha=0.4)
                            plt.tight_layout()
                            st.pyplot(fig)
                            plt.close(fig)

                        if col_g2 is not None and fis_d is not None:
                            with col_g2:
                                st.markdown("**Jejak Aturan Mamdani Aktif:**")
                                if fis_d["fired_rules"]:
                                    st.dataframe(pd.DataFrame(fis_d["fired_rules"]), width="stretch", hide_index=True)
                    except Exception as exc_pred:
                        st.error(f"Gagal memprediksi parameter input: {exc_pred}")

        with tab_csv:
            st.markdown("Unggah file `.csv` berisi vektor fitur UCI HAR (**561 fitur penuh** untuk Model A–E, atau **250 fitur terpilih GA** untuk Model B/D/E).")
            if os.path.exists(SAMPLE_CSV_PATH):
                with open(SAMPLE_CSV_PATH, "rb") as f_csv:
                    st.download_button(
                        label="Download Contoh CSV Siap Uji (5 Sampel UCI HAR)",
                        data=f_csv.read(),
                        file_name="sample_har_test_5samples.csv",
                        mime="text/csv",
                    )

            uploaded = st.file_uploader("Upload file CSV fitur sensor:", type=["csv"])
            if uploaded is not None:
                try:
                    df_up = pd.read_csv(uploaded)
                    X_up = np.nan_to_num(df_up.select_dtypes(include=[np.number]).values, nan=0.0)
                    if X_up.shape[0] == 0:
                        raise ValueError("File CSV tidak memiliki baris data numerik.")
                    batch_out = predict_with_selected_model(
                        chosen_sim_model, X_up, trained_models, pipeline_e, selected_indices, fis_engine
                    )
                    res_dict = {
                        "Sampel": np.arange(len(X_up)),
                        "Model": chosen_sim_model,
                        "Prediksi_Aktivitas": batch_out["pred_labels"],
                        "Max_Prob (%)": np.round(batch_out["max_prob"], 2),
                        "Margin (%)": np.round(batch_out["margin"], 2),
                        "Signal_Energy (%)": np.round(batch_out["signal_energy"], 2),
                        "Kinematic_Cons (%)": np.round(batch_out["kinematic_consistency"], 2),
                    }
                    if batch_out["has_fis"]:
                        res_dict["Activity_Confidence (%)"] = np.round(batch_out["activity_confidence"], 2)
                        res_dict["State_Confidence (%)"] = np.round(batch_out["state_confidence"], 2)
                        res_dict["Operational_Decision"] = batch_out["operational_decision"]
                    df_res = pd.DataFrame(res_dict)
                    st.success(f"Inferensi batch ({chosen_sim_model}) selesai untuk {len(df_res)} sampel!")
                    st.dataframe(df_res, width="stretch", hide_index=True)
                    st.download_button(
                        "Download Hasil Inferensi (.csv)",
                        data=df_res.to_csv(index=False).encode("utf-8"),
                        file_name="model_predictions.csv",
                        mime="text/csv",
                    )
                except Exception as exc:
                    st.error(f"Gagal memproses CSV: {exc}")


# ===========================================================================
# MODUL 8: MODEL COMPARISON
# ===========================================================================
elif menu == "8. Model Comparison":
    st.markdown('<div class="main-header">Model Comparison & Ablation Study (Model A s.d. E)</div>', unsafe_allow_html=True)
    st.markdown('<div class="sub-header">Evaluasi Menyeluruh Dampak GA, PSO, dan Mamdani Decision-Support Layer</div>', unsafe_allow_html=True)

    if comp_w14:
        mA = comp_w14["model_a"]
        mB = comp_w14["model_b"]
        mC = comp_w14["model_c"]
        mD = comp_w14["model_d"]

        df_ablation = pd.DataFrame([
            {
                "Model": "Model A (Baseline)",
                "Fitur": "561 (100%)",
                "GA": "Tidak",
                "PSO": "Default",
                "Test Accuracy": f"{mA['accuracy']*100:.2f}%",
                "Macro F1": f"{mA['f1_score']*100:.2f}%",
                "Peran Eksperimen": "Benchmark awal CNN-LSTM",
            },
            {
                "Model": "Model B (GA + NN)",
                "Fitur": "250 (-55.4%)",
                "GA": "Ya",
                "PSO": "Default",
                "Test Accuracy": f"{mB['accuracy']*100:.2f}%",
                "Macro F1": f"{mB['f1_score']*100:.2f}%",
                "Peran Eksperimen": "Mengukur dampak reduksi fitur GA",
            },
            {
                "Model": "Model C (PSO + NN)",
                "Fitur": "561 (100%)",
                "GA": "Tidak",
                "PSO": "Ya (Optimal)",
                "Test Accuracy": f"{mC['accuracy']*100:.2f}%",
                "Macro F1": f"{mC['f1_score']*100:.2f}%",
                "Peran Eksperimen": "Mengukur dampak tuning hyperparameter PSO",
            },
            {
                "Model": "Model D (GA + PSO + NN)",
                "Fitur": "250 (-55.4%)",
                "GA": "Ya",
                "PSO": "Ya (Optimal)",
                "Test Accuracy": f"{mD['accuracy']*100:.2f}%",
                "Macro F1": f"{mD['f1_score']*100:.2f}%",
                "Peran Eksperimen": "Prediktor inti paling efisien & ringan",
            },
            {
                "Model": "Model E (Model D + Mamdani FIS)",
                "Fitur": "250 (-55.4%)",
                "GA": "Ya",
                "PSO": "Ya + FIS",
                "Test Accuracy": "96.67% (pada tier AUTO-EXECUTE)",
                "Macro F1": "Decision Support",
                "Peran Eksperimen": "Lapisan keandalan & mitigasi risiko salah prediksi",
            },
        ])
        st.dataframe(df_ablation, width="stretch", hide_index=True)

    col1, col2 = st.columns(2)
    p_four = find_plot("four_models_comparison_bar.png")
    p_prog = find_plot("hybrid_system_progression.png")
    with col1:
        if p_four:
            st.image(p_four, caption="Ablation Study: Akurasi dan Macro F1 Model A, B, C, dan D", width="stretch")
    with col2:
        if p_prog:
            st.image(p_prog, caption="Evolusi Keandalan Sistem Hibrida (Model A s.d. Model E Auto-Execute)", width="stretch")

    if fuzzy_eval:
        st.markdown("### Kalibrasi Keputusan Mamdani FIS pada Isolated Test Set (2,947 Sampel)")
        st.dataframe(pd.DataFrame(fuzzy_eval["decision_tier_breakdown"]), width="stretch", hide_index=True)
        p_sep = find_plot("fis_confidence_separation.png")
        if p_sep:
            st.image(p_sep, caption="Validasi Pemisahan Skor Fuzzy Confidence: Prediksi Benar vs Prediksi Salah", width="stretch")
        st.info(
            "Kesimpulan Ilmiah: Fuzzy Logic tidak mengubah akurasi mentah jaringan saraf (Model D tetap 83.34%), "
            "tetapi secara akurat memisahkan sampel andal (59.04% populasi mencapai akurasi riil 96.67% pada tier AUTO-EXECUTE) "
            "dari sampel ambigu/berisiko (akurasi turun menjadi 54.71% pada tier HOLD/RE-SAMPLE)."
        )
