"""
=============================================================================
TUGAS BESAR KECERDASAN BUATAN (TE2514031) - SEMESTER GASAL 2026/2027
Kelompok 13: Human Activity Recognition from Smartphone Sensors
Dashboard Streamlit Terintegrasi (Minggu 15 - Tampilan Vertikal Langsung Kebawah)
Pipeline: Data UCI HAR -> GA (250 Fitur) -> PSO -> CNN-LSTM -> Mamdani FIS
=============================================================================
"""

import json
import os
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import streamlit as st
import torch

from fuzzy_decision_layer import (
    ACTIVITY_NAMES,
    ConfigurableCNNLSTM,
    MamdaniHARFuzzySystem,
    ModelEHybridPipeline,
)

# ---------------------------------------------------------------------------
# 1. Konfigurasi Halaman Streamlit & Path Artefak
# ---------------------------------------------------------------------------
st.set_page_config(
    page_title="HAR Hybrid AI Dashboard | Kelompok 13 (W15)",
    page_icon="🏃",
    layout="wide",
    initial_sidebar_state="expanded",
)

BASE_DIR = os.path.dirname(os.path.abspath(__file__))
PARENT_DIR = os.path.abspath(os.path.join(BASE_DIR, ".."))
PLOTS_DIR = os.path.join(BASE_DIR, "plots")
ARTIFACTS_DIR = os.path.join(BASE_DIR, "artifacts")
UPSTREAM_PLOTS_DIR = os.path.join(ARTIFACTS_DIR, "plots")

MODEL_A_PATH = os.path.join(PARENT_DIR, "W12_Data_Preprocessing_Baseline", "baseline_cnn_lstm.pt")
MODEL_B_PATH = os.path.join(PARENT_DIR, "W13_Genetic_Algorithm", "model_b_ga_cnn_lstm.pt")
MODEL_C_PATH = os.path.join(PARENT_DIR, "W14_PSO_NeuralNetwork", "model_c_pso_cnn_lstm.pt")
MODEL_D_PATH = os.path.join(ARTIFACTS_DIR, "model_d_ga_pso_cnn_lstm.pt")
if not os.path.exists(MODEL_D_PATH):
    MODEL_D_PATH = os.path.join(PARENT_DIR, "W14_PSO_NeuralNetwork", "model_d_ga_pso_cnn_lstm.pt")

COMP_W14_PATH = os.path.join(ARTIFACTS_DIR, "model_comparison_w14.json")
PSO_PATH = os.path.join(ARTIFACTS_DIR, "pso_results.json")
GA_PATH = os.path.join(ARTIFACTS_DIR, "ga_results.json")
BASE_METRICS_PATH = os.path.join(ARTIFACTS_DIR, "baseline_metrics.json")
GA_FEATS_CSV_PATH = os.path.join(ARTIFACTS_DIR, "ga_selected_features.csv")
SAMPLE_SUITE_PATH = os.path.join(ARTIFACTS_DIR, "sample_test_suite.npz")
SAMPLE_CSV_PATH = os.path.join(ARTIFACTS_DIR, "sample_har_test_5samples.csv")
LOCAL_FULL_NPZ_PATH = os.path.join(PARENT_DIR, "W12_Data_Preprocessing_Baseline", "preprocessed_har_data.npz")

FUZZY_EVAL_PATH = os.path.join(BASE_DIR, "fuzzy_evaluation_w15.json")
RULES_CSV_PATH = os.path.join(BASE_DIR, "fuzzy_rules_table.csv")

# Anggota Kelompok 13 & Seed berbasis NIM (Default = NIM terakhir: 04231094)
GROUP_MEMBERS = [
    {"no": 1, "nama": "Ali Rizqi Nupebrianto", "nim": "04231005", "seed": 4231005, "peran": "GA Optimization Specialist"},
    {"no": 2, "nama": "Muhammad Haekal", "nim": "04231063", "seed": 4231063, "peran": "Data Engineer & Pipeline Lead"},
    {"no": 3, "nama": "Teodoro Junior Canoy", "nim": "04231086", "seed": 4231086, "peran": "Deep Learning & PSO Lead"},
    {"no": 4, "nama": "Zuda Ersa Hidayat", "nim": "04231094", "seed": 4231094, "peran": "Fuzzy Logic & Deployment Lead"},
]

# ---------------------------------------------------------------------------
# 2. Custom CSS Styling
# ---------------------------------------------------------------------------
st.markdown(
    """
<style>
    .main-header {
        font-size: 25px;
        font-weight: 700;
        color: #003366;
        margin-top: 8px;
        margin-bottom: 2px;
    }
    .sub-header {
        font-size: 14.5px;
        color: #4A5568;
        margin-bottom: 14px;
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
# 3. Cached Loaders (Artefak, Data & Seluruh Model yang Sebelumnya Ditraining)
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
def load_trained_nn_models():
    """Memuat model CNN-LSTM yang telah ditraining di W12 (A), W13 (B), W14 (C, D)."""
    specs = {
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
    for label, meta in specs.items():
        p = meta["path"]
        if os.path.exists(p):
            ckpt = torch.load(p, map_location="cpu", weights_only=False)
            cfg = ckpt.get("config", meta["default_cfg"])
            model = ConfigurableCNNLSTM(
                num_features=int(ckpt.get("num_features", 250 if meta["uses_ga"] else 561)),
                num_classes=int(ckpt.get("num_classes", 6)),
                cnn_filters=int(cfg.get("cnn_filters", 64)),
                kernel_size=int(cfg.get("kernel_size", 5)),
                lstm_units=int(cfg.get("lstm_units", 64)),
                dropout_rate=float(cfg.get("dropout_rate", 0.3)),
            )
            model.load_state_dict(ckpt["model_state_dict"])
            model.eval()
            loaded[label] = {
                "model": model,
                "uses_ga": meta["uses_ga"],
                "num_features": int(ckpt.get("num_features", 250 if meta["uses_ga"] else 561)),
            }
    return loaded


@st.cache_resource
def get_fis_engine():
    return MamdaniHARFuzzySystem()


def find_plot(filename):
    for d in (
        PLOTS_DIR,
        UPSTREAM_PLOTS_DIR,
        os.path.join(PARENT_DIR, "W14_PSO_NeuralNetwork", "plots"),
        os.path.join(PARENT_DIR, "W13_Genetic_Algorithm", "plots"),
        os.path.join(PARENT_DIR, "W12_Data_Preprocessing_Baseline", "plots"),
    ):
        p = os.path.join(d, filename)
        if os.path.exists(p):
            return p
    return None


def predict_with_trained_model(model_label, X_mat, trained_models, pipeline_e, selected_indices, fis_engine):
    """Menjalankan prediksi batch menggunakan model terlatih (Model A, B, C, D, atau Model E)."""
    X_arr = np.asarray(X_mat, dtype=np.float32)
    if X_arr.ndim == 1:
        X_arr = X_arr.reshape(1, -1)

    if model_label == "Model E (Model D + Mamdani FIS)" and pipeline_e is not None:
        out = pipeline_e.predict_batch(X_arr)
        return {
            "probs": out["probs"],
            "pred_indices": out["pred_indices"],
            "pred_labels": out["pred_labels"],
            "max_prob": out["max_prob"],
            "margin": out["margin"],
            "signal_energy": out["signal_energy"],
            "kinematic_consistency": out["kinematic_consistency"],
            "activity_confidence": out["activity_confidence"],
            "state_confidence": out["state_confidence"],
            "operational_decision": out["operational_decision"],
            "has_fis": True,
        }

    entry = trained_models[model_label]
    if entry["uses_ga"]:
        if X_arr.shape[1] == 561:
            X_in = X_arr[:, selected_indices]
        elif X_arr.shape[1] == len(selected_indices):
            X_in = X_arr
        else:
            raise ValueError(f"Dimensi fitur ({X_arr.shape[1]}) harus 561 atau {len(selected_indices)}.")
    else:
        if X_arr.shape[1] != 561:
            raise ValueError(f"{model_label} membutuhkan 561 fitur penuh (saat ini {X_arr.shape[1]}).")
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
        "activity_confidence": None,
        "state_confidence": None,
        "operational_decision": None,
        "has_fis": False,
    }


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
trained_models = load_trained_nn_models()


# ---------------------------------------------------------------------------
# 4. Sidebar: Informasi Kelompok, Pemilihan Seed NIM Terakhir & Daftar Isi Vertikal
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

nim_options = [f"{m['no']}. {m['nama']} ({m['nim']})" for m in GROUP_MEMBERS]
selected_member_label = st.sidebar.selectbox(
    "Pilih Seed berdasarkan NIM:",
    options=nim_options,
    index=3,  # Default: NIM terakhir 04231094 (Zuda Ersa Hidayat)
)
active_member = GROUP_MEMBERS[nim_options.index(selected_member_label)]
active_seed = active_member["seed"]
st.sidebar.info(f"Seed Aktif: **{active_seed}** (NIM: `{active_member['nim']}`)")

st.sidebar.markdown("### Daftar Bagian (Scroll Kebawah)")
st.sidebar.markdown(
    """
* [1. Overview & Kelompok](#modul-1)
* [2. Dataset Explorer](#modul-2)
* [3. GA Optimization](#modul-3)
* [4. PSO Optimization](#modul-4)
* [5. Neural Network](#modul-5)
* [6. Fuzzy Inference System](#modul-6)
* [7. Prediksi Model Terlatih](#modul-7)
* [8. Model Comparison](#modul-8)
"""
)

st.sidebar.markdown("---")
st.sidebar.success("Status: Minggu 15 — Semua Bagian Ditampilkan Langsung Kebawah")
st.sidebar.caption("Dataset: UCI HAR (ID 240) • Zero Data Leakage")


# ===========================================================================
# BAGIAN 1: OVERVIEW
# ===========================================================================
st.markdown('<div id="modul-1"></div>', unsafe_allow_html=True)
st.markdown('<div class="main-header">1. Human Activity Recognition from Smartphone Sensors</div>', unsafe_allow_html=True)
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

col1, col2 = st.columns([1.65, 1.35])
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
1. **Ali Rizqi Nupebrianto** (`04231005`) — *GA Optimization Specialist*
2. **Muhammad Haekal** (`04231063`) — *Data Engineer & Pipeline Lead*
3. **Teodoro Junior Canoy** (`04231086`) — *Deep Learning & PSO Lead*
4. **Zuda Ersa Hidayat** (`04231094`) — *Fuzzy Logic & Deployment Lead*

**Informasi Akademik:**
* Mata Kuliah: Kecerdasan Buatan (`TE2514031`)
* Dosen Pengampu: Ir. Muhammad Ridho Dewanto, S.T., M.T.
* Institusi: Institut Teknologi Kalimantan (ITK)
* Sumber Data: UCI ML Repository ID 240 (`Human Activity Recognition Using Smartphones`)
"""
    )


# ===========================================================================
# BAGIAN 2: DATASET EXPLORER
# ===========================================================================
st.markdown("---")
st.markdown('<div id="modul-2"></div>', unsafe_allow_html=True)
st.markdown('<div class="main-header">2. Dataset Explorer: UCI HAR (ID 240)</div>', unsafe_allow_html=True)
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
# BAGIAN 3: GA OPTIMIZATION
# ===========================================================================
st.markdown("---")
st.markdown('<div id="modul-3"></div>', unsafe_allow_html=True)
st.markdown('<div class="main-header">3. Genetic Algorithm (GA) — Seleksi Fitur</div>', unsafe_allow_html=True)
st.markdown('<div class="sub-header">Reduksi Dimensi Kromosom 561-Bit Menjadi 250 Fitur Paling Informatif (-55.44%)</div>', unsafe_allow_html=True)

c1, c2, c3, c4 = st.columns(4)
c1.metric("Fitur Awal", "561 Fitur")
c2.metric("Fitur Terpilih (Best Seed)", "250 Fitur", "-55.44%")
c3.metric("Best Fitness (Multi-Seed)", "0.9125")
c4.metric("Best Val Acc (Surrogate)", "97.68%")

st.latex(r"\text{Fitness}(c) = 0.85 \cdot \text{Akurasi}_{\text{val}}(c) + 0.15 \cdot \left(1 - \frac{\sum_{j=1}^{561} c_j}{561}\right)")

col1, col2 = st.columns(2)
p_gaconv = find_plot("ga_convergence_multiseed.png")
p_gared = find_plot("ga_feature_reduction_bar.png")
with col1:
    if p_gaconv:
        st.image(p_gaconv, caption="Kurva Konvergensi Multi-Seed GA", width="stretch")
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
        })
    st.dataframe(pd.DataFrame(rows_ga), width="stretch", hide_index=True)

if df_ga_feats is not None:
    st.markdown("### Daftar 250 Fitur Terpilih (Hasil Seed Terbaik 123)")
    q = st.text_input("Filter nama fitur (mis. Mag, Gyro, sma):", "")
    view_df = df_ga_feats[df_ga_feats.iloc[:, 1].astype(str).str.contains(q, case=False)] if q else df_ga_feats
    st.dataframe(view_df, width="stretch", height=260, hide_index=True)


# ===========================================================================
# BAGIAN 4: PSO OPTIMIZATION
# ===========================================================================
st.markdown("---")
st.markdown('<div id="modul-4"></div>', unsafe_allow_html=True)
st.markdown('<div class="main-header">4. Particle Swarm Optimization (PSO) — Tuning Hyperparameter</div>', unsafe_allow_html=True)
st.markdown('<div class="sub-header">Eksplorasi Ruang 5 Dimensi untuk Arsitektur CNN-LSTM Optimal</div>', unsafe_allow_html=True)

if pso_data:
    cfg = pso_data["gbest_config"]
    c1, c2, c3, c4, c5 = st.columns(5)
    c1.metric("CNN Filters", f"{cfg['cnn_filters']}")
    c2.metric("Kernel Size", f"{cfg['kernel_size']}")
    c3.metric("LSTM Units", f"{cfg['lstm_units']}")
    c4.metric("Dropout Rate", f"{cfg['dropout_rate']}")
    c5.metric("Learning Rate", f"{cfg['learning_rate']}")
    st.success(f"Global Best Validation Macro F1: **{pso_data['gbest_val_f1']*100:.2f}%**")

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
# BAGIAN 5: NEURAL NETWORK
# ===========================================================================
st.markdown("---")
st.markdown('<div id="modul-5"></div>', unsafe_allow_html=True)
st.markdown('<div class="main-header">5. Neural Network: Evaluasi CNN-LSTM (Model A, B, C, D)</div>', unsafe_allow_html=True)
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

st.markdown("### Confusion Matrix Model Pembanding Lainnya (Model A, B, C)")
ca, cb, cc = st.columns(3)
if find_plot("baseline_confusion_matrix.png"):
    ca.image(find_plot("baseline_confusion_matrix.png"), caption="Model A (Baseline)", width="stretch")
if find_plot("model_b_confusion_matrix.png"):
    cb.image(find_plot("model_b_confusion_matrix.png"), caption="Model B (GA+NN)", width="stretch")
if find_plot("model_c_confusion_matrix.png"):
    cc.image(find_plot("model_c_confusion_matrix.png"), caption="Model C (PSO+NN)", width="stretch")


# ===========================================================================
# BAGIAN 6: FUZZY INFERENCE (TANPA 4. QUALITY ASSURANCE & SKENARIO EKSTREM)
# ===========================================================================
st.markdown("---")
st.markdown('<div id="modul-6"></div>', unsafe_allow_html=True)
st.markdown('<div class="main-header">6. Mamdani Fuzzy Inference System (FIS Layer)</div>', unsafe_allow_html=True)
st.markdown('<div class="sub-header">Transformasi Probabilitas Model D & Konsistensi Kinematik Menjadi Activity & State Confidence</div>', unsafe_allow_html=True)

if fuzzy_eval:
    sep = fuzzy_eval["confidence_separation"]
    c1, c2, c3 = st.columns(3)
    c1.metric("Total Aturan Mamdani", "27 Rules")
    c2.metric("Mean Conf. (Prediksi Benar)", f"{sep['correct_mean_act_conf']:.2f}%")
    c3.metric("Mean Conf. (Prediksi Salah)", f"{sep['incorrect_mean_act_conf']:.2f}%", f"Gap +{sep['correct_mean_act_conf']-sep['incorrect_mean_act_conf']:.1f}%")

st.markdown("#### 1. Fungsi Keanggotaan & Control Surface")
p_mf = find_plot("fis_membership_functions.png")
p_sf = find_plot("fis_control_surface.png")
col_mf1, col_mf2 = st.columns(2)
with col_mf1:
    if p_mf:
        st.image(p_mf, caption="Fungsi Keanggotaan 3 Variabel Input dan 2 Variabel Output Mamdani FIS", width="stretch")
with col_mf2:
    if p_sf:
        st.image(p_sf, caption="Control Surface: Pengaruh Max Probability & Margin pada Konsistensi Kinematik", width="stretch")

st.markdown("#### 2. Simulator Interaktif Defuzzifikasi Centroid Mamdani")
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

fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(12, 3.4))
u = fis_engine.u
ax1.fill_between(u, 0, sim_res["agg_act_curve"], color="#1E8449", alpha=0.45, label="Agregasi Output")
ax1.plot(u, sim_res["agg_act_curve"], color="#145A32", linewidth=2)
ax1.axvline(sim_res["activity_confidence"], color="#C0392B", linestyle="--", linewidth=2, label=f"Centroid = {sim_res['activity_confidence']:.1f}%")
ax1.set_title("Defuzzifikasi Activity Confidence", fontweight="bold")
ax1.set_ylim(0, 1.05); ax1.grid(True, linestyle="--", alpha=0.4); ax1.legend()

ax2.fill_between(u, 0, sim_res["agg_state_curve"], color="#2980B9", alpha=0.45, label="Agregasi Output")
ax2.plot(u, sim_res["agg_state_curve"], color="#1F4E79", linewidth=2)
ax2.axvline(sim_res["state_confidence"], color="#C0392B", linestyle="--", linewidth=2, label=f"Centroid = {sim_res['state_confidence']:.1f}%")
ax2.set_title("Defuzzifikasi State Confidence", fontweight="bold")
ax2.set_ylim(0, 1.05); ax2.grid(True, linestyle="--", alpha=0.4); ax2.legend()
plt.tight_layout()
st.pyplot(fig)
plt.close(fig)

if sim_res["fired_rules"]:
    st.markdown("**Aturan Mamdani yang Terpicu (Firing Strength > 0):**")
    st.dataframe(pd.DataFrame(sim_res["fired_rules"]), width="stretch", hide_index=True)

if df_rules is not None:
    st.markdown("#### 3. Tabel 27 Aturan Lengkap Mamdani FIS")
    st.dataframe(df_rules, width="stretch", hide_index=True, height=340)


# ===========================================================================
# BAGIAN 7: PREDIKSI MENGGUNAKAN MODEL YANG SEBELUMNYA DITRAINING
# ===========================================================================
st.markdown("---")
st.markdown('<div id="modul-7"></div>', unsafe_allow_html=True)
st.markdown('<div class="main-header">7. Prediksi Menggunakan Model yang Sebelumnya Ditraining</div>', unsafe_allow_html=True)
st.markdown(
    '<div class="sub-header">Inferensi Nyata dari Checkpoint Model Terlatih (Model A, B, C, D & Model E) dengan Seed NIM Aktif</div>',
    unsafe_allow_html=True,
)

available_pred_models = list(trained_models.keys())
if pipeline_e is not None:
    available_pred_models.append("Model E (Model D + Mamdani FIS)")

if not available_pred_models:
    st.error("Belum ada checkpoint model (.pt) yang ditemukan.")
else:
    default_model_idx = available_pred_models.index("Model E (Model D + Mamdani FIS)") if "Model E (Model D + Mamdani FIS)" in available_pred_models else 0
    chosen_pred_model = st.selectbox(
        "Pilih Model Terlatih untuk Prediksi:",
        options=available_pred_models,
        index=default_model_idx,
    )
    compare_all_trained = st.checkbox("Sekaligus tampilkan perbandingan hasil prediksi semua model terlatih (A–E)", value=True)

    # --- A. Prediksi Sampel Nyata Test Set (Seed dari NIM Terakhir) ---
    st.markdown("#### A. Prediksi Sampel Uji Nyata dari Test Set")
    if test_bundle is not None:
        st.caption(f"Sumber data aktif: **{test_bundle['source_label']}** | Seed acak aktif: **`{active_seed}`** ({active_member['nama']} - `{active_member['nim']}`)")
        n_total = len(test_bundle["X"])

        # Inisialisasi RNG berdasarkan NIM terpilih agar sampel awal deterministik sesuai seed NIM
        if st.session_state.get("last_active_seed") != active_seed:
            st.session_state.last_active_seed = active_seed
            rng_nim = np.random.default_rng(active_seed)
            st.session_state.selected_sample_idx = int(rng_nim.integers(0, n_total))
            st.session_state.nim_rng_step = 1

        col_btn1, col_btn2 = st.columns([1, 2])
        with col_btn1:
            if st.button("Acak Sampel Uji (Sesuai Seed NIM)", width="stretch"):
                step = st.session_state.get("nim_rng_step", 1) + 1
                st.session_state.nim_rng_step = step
                rng_btn = np.random.default_rng(active_seed + step)
                st.session_state.selected_sample_idx = int(rng_btn.integers(0, n_total))
        with col_btn2:
            idx_input = st.number_input(
                f"Pilih Indeks Sampel (0 s.d. {n_total - 1}):",
                min_value=0,
                max_value=n_total - 1,
                value=st.session_state.selected_sample_idx,
                step=1,
            )
            st.session_state.selected_sample_idx = int(idx_input)

        s_idx = st.session_state.selected_sample_idx
        x_vec = test_bundle["X"][s_idx]
        actual_act = test_bundle["activity_names"][int(test_bundle["y"][s_idx])]

        pred_out = predict_with_trained_model(chosen_pred_model, x_vec, trained_models, pipeline_e, selected_indices, fis_engine)
        pred_lbl = pred_out["pred_labels"][0]
        max_p = float(pred_out["max_prob"][0])
        marg_p = float(pred_out["margin"][0])
        sig_e = float(pred_out["signal_energy"][0])
        kin_c = float(pred_out["kinematic_consistency"][0])
        is_match = pred_lbl == actual_act

        c1, c2, c3, c4 = st.columns(4)
        c1.metric(f"Prediksi ({chosen_pred_model.split()[0]} {chosen_pred_model.split()[1]})", pred_lbl, "Benar" if is_match else f"Aktual: {actual_act}")
        c2.metric("Max Probability", f"{max_p:.2f}%", f"Margin: {marg_p:.2f}%")
        c3.metric("Signal Energy", f"{sig_e:.1f}%", f"Kin. Cons: {kin_c:.1f}%")
        if pred_out["has_fis"]:
            act_c = float(pred_out["activity_confidence"][0])
            st_c = float(pred_out["state_confidence"][0])
            dec = pred_out["operational_decision"][0]
            c4.metric("Activity Confidence", f"{act_c:.2f}%", f"State Conf: {st_c:.2f}%")
            fis_d = fis_engine.infer(max_p, marg_p, kin_c, return_details=True)
            render_decision_banner(dec, fis_d["decision_description"])
        else:
            c4.metric("Aktual (Ground Truth)", actual_act, "Sesuai" if is_match else "Berbeda")

        probs_df = pd.DataFrame({
            "Aktivitas": ACTIVITY_NAMES,
            "Probabilitas (%)": pred_out["probs"][0] * 100.0,
        })
        fig_p, ax_p = plt.subplots(figsize=(8, 3.0))
        cols_bar = ["#1E8449" if act == pred_lbl else "#7F8C8D" for act in probs_df["Aktivitas"]]
        ax_p.barh(probs_df["Aktivitas"], probs_df["Probabilitas (%)"], color=cols_bar)
        ax_p.set_xlim(0, 105)
        ax_p.set_xlabel("Probabilitas Softmax (%)")
        ax_p.set_title(f"Distribusi Probabilitas Output {chosen_pred_model} (Sampel #{s_idx})", fontweight="bold")
        ax_p.invert_yaxis()
        ax_p.grid(axis="x", linestyle="--", alpha=0.4)
        plt.tight_layout()
        st.pyplot(fig_p)
        plt.close(fig_p)

        if compare_all_trained:
            st.markdown("**Perbandingan Prediksi Seluruh Model Terlatih pada Sampel Ini:**")
            cmp_rows = []
            for m_lbl in available_pred_models:
                res_m = predict_with_trained_model(m_lbl, x_vec, trained_models, pipeline_e, selected_indices, fis_engine)
                row_m = {
                    "Model Terlatih": m_lbl,
                    "Prediksi": res_m["pred_labels"][0],
                    "Aktual": actual_act,
                    "Status": "Benar" if res_m["pred_labels"][0] == actual_act else "Salah",
                    "Max Prob (%)": round(float(res_m["max_prob"][0]), 2),
                    "Margin (%)": round(float(res_m["margin"][0]), 2),
                    "Activity Conf (%)": f"{float(res_m['activity_confidence'][0]):.2f}" if res_m["has_fis"] else "-",
                    "Keputusan FIS": res_m["operational_decision"][0] if res_m["has_fis"] else "-",
                }
                cmp_rows.append(row_m)
            st.dataframe(pd.DataFrame(cmp_rows), width="stretch", hide_index=True)

    # --- B. Upload File CSV (Batch Inference Model Terlatih) ---
    st.markdown("#### B. Upload File CSV (Batch Inference Model Terlatih)")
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
            X_up = df_up.select_dtypes(include=[np.number]).values
            batch_out = predict_with_trained_model(chosen_pred_model, X_up, trained_models, pipeline_e, selected_indices, fis_engine)
            df_res = pd.DataFrame({
                "Sampel": np.arange(len(X_up)),
                "Model": chosen_pred_model,
                "Prediksi_Aktivitas": batch_out["pred_labels"],
                "Max_Prob (%)": np.round(batch_out["max_prob"], 2),
                "Margin (%)": np.round(batch_out["margin"], 2),
                "Signal_Energy (%)": np.round(batch_out["signal_energy"], 2),
                "Kinematic_Cons (%)": np.round(batch_out["kinematic_consistency"], 2),
            })
            if batch_out["has_fis"]:
                df_res["Activity_Confidence (%)"] = np.round(batch_out["activity_confidence"], 2)
                df_res["State_Confidence (%)"] = np.round(batch_out["state_confidence"], 2)
                df_res["Operational_Decision"] = batch_out["operational_decision"]

            st.success(f"Inferensi batch dengan {chosen_pred_model} selesai untuk {len(df_res)} sampel!")
            st.dataframe(df_res, width="stretch", hide_index=True)
            st.download_button(
                "Download Hasil Inferensi (.csv)",
                data=df_res.to_csv(index=False).encode("utf-8"),
                file_name="trained_model_predictions.csv",
                mime="text/csv",
            )
        except Exception as exc:
            st.error(f"Gagal memproses CSV: {exc}")

    # --- C. Simulasi Input Manual ke Lapisan Keputusan Fuzzy ---
    st.markdown("#### C. Simulasi Input Manual ke Lapisan Keputusan Fuzzy")
    mc1, mc2, mc3, mc4 = st.columns(4)
    m_cls = mc1.selectbox("Kelas Prediksi NN", ACTIVITY_NAMES, index=ACTIVITY_NAMES.index("STANDING"))
    m_pmax = mc2.number_input("Max Prob (%)", 0.0, 100.0, 85.0)
    m_margin = mc3.number_input("Margin P1-P2 (%)", 0.0, 100.0, 68.0)
    m_energy = mc4.number_input("Signal Energy (%)", 0.0, 100.0, 5.0)

    cls_idx = ACTIVITY_NAMES.index(m_cls)
    k_cons = fis_engine.compute_kinematic_consistency(cls_idx, m_energy)
    man_out = fis_engine.infer(m_pmax, m_margin, k_cons, return_details=True)

    rc1, rc2, rc3 = st.columns(3)
    rc1.metric("Kinematic Consistency", f"{k_cons:.1f}%")
    rc2.metric("Activity Confidence", f"{man_out['activity_confidence']:.2f}%")
    rc3.metric("State Confidence", f"{man_out['state_confidence']:.2f}%")
    render_decision_banner(man_out["operational_decision"], man_out["decision_description"])


# ===========================================================================
# BAGIAN 8: MODEL COMPARISON
# ===========================================================================
st.markdown("---")
st.markdown('<div id="modul-8"></div>', unsafe_allow_html=True)
st.markdown('<div class="main-header">8. Model Comparison & Ablation Study (Model A s.d. E)</div>', unsafe_allow_html=True)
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
