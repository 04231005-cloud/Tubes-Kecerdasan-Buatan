"""
=============================================================================
TUGAS BESAR KECERDASAN BUATAN (TE2514031) - SEMESTER GASAL 2026/2027
Kelompok 13: Human Activity Recognition from Smartphone Sensors
Dashboard Streamlit Terintegrasi FINAL (Minggu 12 s.d. Minggu 16 UAS)

Fitur Utama Single-File Dashboard:
  1. Integrasi Progress Lengkap W12 -> W13 -> W14 -> W15 -> W16 dalam 1 file.
  2. Dokumentasi & Kalkulator Perhitungan Filter Data Sebelumnya:
     - Filter Sinyal Sensor 50 Hz (Butterworth 20 Hz & 0.3 Hz, Windowing 128, Normalisasi [-1, 1])
     - Subject-Wise Split Filter (Zero Data Leakage: 16 Train / 5 Val / 9 Test)
     - Evolutionary Feature Filter (GA 561 -> 250 Fitur, Multi-Objective Fitness)
     - Signal Energy & Kinematic Consistency Filter untuk Mamdani FIS
  3. Simulasi Interaktif Multi-Metode (Model A, B, C, D, Model E + Opsi FIS Layer)
     dengan dukungan Sampel Uji Nyata, Upload CSV Batch, dan What-If Noise Simulator.
=============================================================================
"""

import json
import os
import time
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import streamlit as st
import torch
import torch.nn as nn

# ---------------------------------------------------------------------------
# 1. Konfigurasi Halaman & Path Multi-Direktori
# ---------------------------------------------------------------------------
st.set_page_config(
    page_title="HAR Hybrid AI FINAL | Kelompok 13 (W12–W16)",
    page_icon="🏃",
    layout="wide",
    initial_sidebar_state="expanded",
)

BASE_DIR = os.path.dirname(os.path.abspath(__file__))
PARENT_DIR = os.path.abspath(os.path.join(BASE_DIR, ".."))

W12_DIR = os.path.join(PARENT_DIR, "W12_Data_Preprocessing_Baseline")
W13_DIR = os.path.join(PARENT_DIR, "W13_Genetic_Algorithm")
W14_DIR = os.path.join(PARENT_DIR, "W14_PSO_NeuralNetwork")
W15_DIR = os.path.join(PARENT_DIR, "W15_Fuzzy_Deployment")
W15_ART_DIR = os.path.join(W15_DIR, "artifacts")
RAW_DATASET_DIR = os.path.join(
    PARENT_DIR,
    "human+activity+recognition+using+smartphones",
    "UCI HAR Dataset",
    "UCI HAR Dataset",
)

ACTIVITY_NAMES = [
    "WALKING",
    "WALKING_UPSTAIRS",
    "WALKING_DOWNSTAIRS",
    "SITTING",
    "STANDING",
    "LAYING",
]
DYNAMIC_CLASS_IDS = {0, 1, 2}
STATIC_CLASS_IDS = {3, 4, 5}

# Indeks fitur energi akselerasi pada 561 fitur UCI HAR (keduanya lolos seleksi GA W13)
IDX_BODY_ACC_MAG_STD = 201   # tBodyAccMag-std()
IDX_FREQ_ACC_MAG_MEAN = 502  # fBodyAccMag-mean()

# Fallback 250 indeks fitur terpilih GA (Seed Terbaik 123) jika JSON tidak ditemukan
DEFAULT_GA_INDICES = [
    0, 3, 5, 6, 7, 9, 10, 11, 17, 18, 22, 24, 27, 28, 29, 32, 34, 36, 40, 46,
    47, 53, 57, 59, 66, 67, 69, 72, 74, 76, 81, 82, 84, 85, 92, 96, 97, 98, 100, 102,
    103, 104, 105, 106, 107, 109, 111, 112, 115, 117, 119, 125, 132, 134, 135, 139, 140, 142, 145, 146,
    148, 149, 151, 152, 154, 155, 156, 159, 161, 162, 163, 168, 175, 178, 179, 180, 181, 182, 183, 184,
    186, 187, 189, 191, 192, 195, 197, 198, 199, 201, 202, 206, 207, 208, 211, 212, 213, 214, 219, 220,
    221, 224, 226, 227, 228, 230, 231, 240, 246, 248, 249, 251, 260, 262, 265, 266, 268, 270, 271, 272,
    273, 274, 276, 277, 279, 281, 286, 293, 294, 295, 296, 300, 303, 304, 305, 307, 312, 313, 315, 318,
    319, 321, 323, 324, 330, 334, 337, 341, 343, 347, 348, 350, 351, 353, 354, 356, 357, 358, 359, 361,
    364, 367, 371, 373, 375, 376, 377, 379, 381, 382, 384, 385, 386, 387, 389, 391, 392, 401, 402, 405,
    410, 414, 415, 416, 419, 420, 421, 422, 423, 425, 427, 429, 431, 432, 435, 436, 440, 444, 445, 446,
    448, 449, 451, 454, 455, 457, 460, 461, 463, 465, 466, 467, 474, 475, 480, 481, 482, 485, 486, 488,
    489, 493, 500, 501, 502, 505, 506, 507, 512, 514, 515, 517, 518, 519, 521, 523, 526, 528, 532, 535,
    537, 540, 542, 547, 548, 549, 552, 555, 557, 558,
]

METHOD_SPECS = {
    "Model A: Baseline CNN-LSTM": {
        "short": "Model A (Baseline)",
        "features": 561,
        "uses_ga": False,
        "uses_pso": False,
        "uses_fis": False,
        "default_cfg": {"cnn_filters": 64, "kernel_size": 5, "lstm_units": 64, "dropout_rate": 0.3, "learning_rate": 0.001},
        "desc": "561 fitur penuh tanpa seleksi GA + hyperparameter default.",
    },
    "Model B: GA + CNN-LSTM": {
        "short": "Model B (GA+NN)",
        "features": 250,
        "uses_ga": True,
        "uses_pso": False,
        "uses_fis": False,
        "default_cfg": {"cnn_filters": 64, "kernel_size": 5, "lstm_units": 64, "dropout_rate": 0.3, "learning_rate": 0.001},
        "desc": "250 fitur terseleksi GA (-55.44%) + hyperparameter default.",
    },
    "Model C: PSO + CNN-LSTM": {
        "short": "Model C (PSO+NN)",
        "features": 561,
        "uses_ga": False,
        "uses_pso": True,
        "uses_fis": False,
        "default_cfg": {"cnn_filters": 96, "kernel_size": 5, "lstm_units": 76, "dropout_rate": 0.45, "learning_rate": 0.00122},
        "desc": "561 fitur penuh + 5 hyperparameter optimal hasil PSO.",
    },
    "Model D: GA + PSO + CNN-LSTM": {
        "short": "Model D (GA+PSO+NN)",
        "features": 250,
        "uses_ga": True,
        "uses_pso": True,
        "uses_fis": False,
        "default_cfg": {"cnn_filters": 96, "kernel_size": 5, "lstm_units": 76, "dropout_rate": 0.45, "learning_rate": 0.00122},
        "desc": "250 fitur terseleksi GA + hyperparameter optimal hasil PSO.",
    },
    "Model E: Hybrid Lengkap (GA+PSO+CNN-LSTM+Mamdani FIS)": {
        "short": "Model E (Full Hybrid+FIS)",
        "features": 250,
        "uses_ga": True,
        "uses_pso": True,
        "uses_fis": True,
        "default_cfg": {"cnn_filters": 96, "kernel_size": 5, "lstm_units": 76, "dropout_rate": 0.45, "learning_rate": 0.00122},
        "desc": "Model D + Lapisan Keputusan Mamdani FIS (27 aturan + konsistensi kinematik).",
    },
}


def resolve_file(filename, search_dirs):
    """Mencari berkas di beberapa kandidat direktori proyek secara berurutan."""
    for d in search_dirs:
        p = os.path.join(d, filename)
        if os.path.exists(p):
            return p
    return None


# ---------------------------------------------------------------------------
# 2. CSS Styling
# ---------------------------------------------------------------------------
st.markdown(
    """
<style>
    .main-header {
        font-size: 27px;
        font-weight: 700;
        color: #003366;
        margin-bottom: 2px;
    }
    .sub-header {
        font-size: 15px;
        color: #4A5568;
        margin-bottom: 16px;
    }
    .hero-banner {
        background: linear-gradient(90deg, #002B5B 0%, #1F4E79 60%, #2B6CB0 100%);
        color: #FFFFFF;
        padding: 18px 22px;
        border-radius: 10px;
        margin-bottom: 16px;
    }
    .formula-card {
        background-color: #F8FAFC;
        border-left: 5px solid #1F4E79;
        padding: 12px 16px;
        border-radius: 6px;
        margin-bottom: 10px;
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
# 3. Arsitektur Neural Network & Mamdani Fuzzy Inference System (Self-Contained)
# ---------------------------------------------------------------------------
class ConfigurableCNNLSTM(nn.Module):
    """Arsitektur 1D-CNN + LSTM terpadu untuk Model A, B, C, dan D."""

    def __init__(self, num_features, num_classes=6, cnn_filters=64, kernel_size=5, lstm_units=64, dropout_rate=0.3):
        super().__init__()
        pad = kernel_size // 2
        self.conv1 = nn.Conv1d(in_channels=1, out_channels=cnn_filters, kernel_size=kernel_size, padding=pad)
        self.bn1 = nn.BatchNorm1d(cnn_filters)
        self.relu = nn.ReLU()
        self.pool = nn.MaxPool1d(kernel_size=2)
        self.lstm = nn.LSTM(
            input_size=cnn_filters,
            hidden_size=lstm_units,
            num_layers=1,
            batch_first=True,
        )
        self.dropout = nn.Dropout(dropout_rate)
        self.fc = nn.Linear(lstm_units, num_classes)

    def forward(self, x):
        x = x.unsqueeze(1)
        x = self.conv1(x)
        x = self.bn1(x)
        x = self.relu(x)
        x = self.pool(x)
        x = x.permute(0, 2, 1)
        _, (hn, _) = self.lstm(x)
        out = self.dropout(hn[-1])
        return self.fc(out)


def trimf(x: np.ndarray, params: tuple) -> np.ndarray:
    a, b, c = params
    y = np.zeros_like(x, dtype=float)
    if b > a:
        idx = (x >= a) & (x <= b)
        y[idx] = (x[idx] - a) / (b - a)
    if c > b:
        idx = (x > b) & (x <= c)
        y[idx] = (c - x[idx]) / (c - b)
    if a == b:
        y[x == a] = 1.0
    if b == c:
        y[x == c] = 1.0
    return np.clip(y, 0.0, 1.0)


def trapmf(x: np.ndarray, params: tuple) -> np.ndarray:
    a, b, c, d = params
    y = np.zeros_like(x, dtype=float)
    if b > a:
        idx = (x >= a) & (x < b)
        y[idx] = (x[idx] - a) / (b - a)
    else:
        y[(x >= a) & (x <= b)] = 1.0
    y[(x >= b) & (x <= c)] = 1.0
    if d > c:
        idx = (x > c) & (x <= d)
        y[idx] = (d - x[idx]) / (d - c)
    else:
        y[(x >= c) & (x <= d)] = 1.0
    return np.clip(y, 0.0, 1.0)


def eval_mf(val: float, mf_def: tuple) -> float:
    kind, params = mf_def
    arr = np.array([float(val)], dtype=float)
    return float(trimf(arr, params)[0] if kind == "trimf" else trapmf(arr, params)[0])


def eval_mf_curve(u: np.ndarray, mf_def: tuple) -> np.ndarray:
    kind, params = mf_def
    return trimf(u, params) if kind == "trimf" else trapmf(u, params)


class MamdaniHARFuzzySystem:
    """Mamdani FIS lengkap (3 input, 2 output, 27 aturan, Centroid 1.001 titik)."""

    def __init__(self, resolution: int = 1001):
        self.u = np.linspace(0.0, 100.0, resolution)
        self.input_mfs = {
            "max_prob": {
                "Low": ("trapmf", (0.0, 0.0, 45.0, 65.0)),
                "Medium": ("trimf", (50.0, 68.0, 84.0)),
                "High": ("trapmf", (75.0, 86.0, 100.0, 100.0)),
            },
            "margin": {
                "Ambiguous": ("trapmf", (0.0, 0.0, 15.0, 35.0)),
                "Moderate": ("trimf", (20.0, 45.0, 70.0)),
                "Distinct": ("trapmf", (55.0, 75.0, 100.0, 100.0)),
            },
            "kinematic_cons": {
                "Conflict": ("trapmf", (0.0, 0.0, 25.0, 45.0)),
                "Transitional": ("trimf", (35.0, 55.0, 75.0)),
                "Consistent": ("trapmf", (65.0, 85.0, 100.0, 100.0)),
            },
        }
        self.output_mfs = {
            "activity_conf": {
                "Uncertain": ("trapmf", (0.0, 0.0, 20.0, 38.0)),
                "Low_Review": ("trimf", (28.0, 45.0, 62.0)),
                "Reliable": ("trimf", (55.0, 72.0, 86.0)),
                "High_Trust": ("trapmf", (78.0, 90.0, 100.0, 100.0)),
            },
            "state_conf": {
                "Hold_Anomaly": ("trapmf", (0.0, 0.0, 22.0, 42.0)),
                "Monitor": ("trimf", (32.0, 52.0, 70.0)),
                "Stable": ("trapmf", (62.0, 82.0, 100.0, 100.0)),
            },
        }
        self._out_act_curves = {k: eval_mf_curve(self.u, v) for k, v in self.output_mfs["activity_conf"].items()}
        self._out_state_curves = {k: eval_mf_curve(self.u, v) for k, v in self.output_mfs["state_conf"].items()}
        self.rules = self._build_rule_base()

    def _build_rule_base(self):
        rules, rule_id = [], 1
        for p in ["Low", "Medium", "High"]:
            for m in ["Ambiguous", "Moderate", "Distinct"]:
                for k in ["Conflict", "Transitional", "Consistent"]:
                    if k == "Conflict":
                        if p == "High" and m == "Distinct":
                            act_out, state_out = "Low_Review", "Hold_Anomaly"
                            rationale = "Anomali: Probabilitas NN tinggi namun energi sensor kontradiktif."
                        elif p in ("High", "Medium") and m in ("Moderate", "Distinct"):
                            act_out, state_out = "Uncertain", "Hold_Anomaly"
                            rationale = "Konflik kinematik melemahkan validitas prediksi moderat."
                        else:
                            act_out, state_out = "Uncertain", "Hold_Anomaly"
                            rationale = "Probabilitas rendah dan sinyal sensor bertentangan."
                    elif k == "Transitional":
                        if p == "High" and m in ("Distinct", "Moderate"):
                            act_out, state_out = "Reliable", "Monitor"
                            rationale = "Prediksi tinggi dengan margin memadai pada zona energi transisi."
                        elif p in ("High", "Medium") and m in ("Moderate", "Distinct", "Ambiguous"):
                            act_out, state_out = "Low_Review", "Monitor"
                            rationale = "Keyakinan sedang atau kelas bersaing di zona transisi."
                        else:
                            act_out, state_out = "Uncertain", "Hold_Anomaly"
                            rationale = "Probabilitas rendah di fase transisi tidak stabil."
                    else:
                        if p == "High" and m == "Distinct":
                            act_out, state_out = "High_Trust", "Stable"
                            rationale = "Optimal: Probabilitas tinggi, margin tegas, dan fisik konsisten."
                        elif p == "High" and m == "Moderate":
                            act_out, state_out = "Reliable", "Stable"
                            rationale = "Andal: Probabilitas tinggi dan energi fisik sesuai."
                        elif p == "High" and m == "Ambiguous":
                            act_out, state_out = "Low_Review", "Monitor"
                            rationale = "Energi sesuai namun ada dua kandidat kelas berdekatan."
                        elif p == "Medium" and m == "Distinct":
                            act_out, state_out = "Reliable", "Stable"
                            rationale = "Cukup andal: Margin antar kelas jelas dan fisik konsisten."
                        elif p == "Medium" and m == "Moderate":
                            act_out, state_out = "Reliable", "Monitor"
                            rationale = "Prediksi wajar dengan keyakinan moderat yang konsisten."
                        elif p == "Medium" and m == "Ambiguous":
                            act_out, state_out = "Low_Review", "Monitor"
                            rationale = "Ambiguitas kelas mirip (mis. Sitting vs Standing)."
                        elif p == "Low" and m == "Distinct":
                            act_out, state_out = "Low_Review", "Monitor"
                            rationale = "Distribusi probabilitas menyebar meski fisik konsisten."
                        else:
                            act_out, state_out = "Uncertain", "Hold_Anomaly"
                            rationale = "Probabilitas rendah dan ambigu; tahan keputusan."

                    rules.append({
                        "rule_id": f"R{rule_id:02d}",
                        "max_prob": p,
                        "margin": m,
                        "kinematic_cons": k,
                        "activity_conf": act_out,
                        "state_conf": state_out,
                        "rationale": rationale,
                    })
                    rule_id += 1
        return rules

    @staticmethod
    def compute_signal_energy_from_features(x_vec: np.ndarray, selected_indices=None) -> tuple:
        """Menghitung Signal Energy (0-100%) dan mengembalikan komponen (energy, v1, v2)."""
        x_arr = np.asarray(x_vec, dtype=float).ravel()
        if x_arr.shape[0] == 561:
            v1 = float(x_arr[IDX_BODY_ACC_MAG_STD])
            v2 = float(x_arr[IDX_FREQ_ACC_MAG_MEAN])
        elif selected_indices is not None and x_arr.shape[0] == len(selected_indices):
            pos1 = selected_indices.index(IDX_BODY_ACC_MAG_STD)
            pos2 = selected_indices.index(IDX_FREQ_ACC_MAG_MEAN)
            v1 = float(x_arr[pos1])
            v2 = float(x_arr[pos2])
        else:
            rms = float(np.sqrt(np.mean(x_arr ** 2)))
            return float(np.clip(rms * 100.0, 0.0, 100.0)), rms, rms

        raw_avg = 0.5 * (v1 + v2)
        energy = float(np.clip((raw_avg + 1.0) / 2.0 * 100.0, 0.0, 100.0))
        return energy, v1, v2

    @staticmethod
    def compute_kinematic_consistency(pred_class_idx: int, signal_energy: float) -> float:
        if pred_class_idx in STATIC_CLASS_IDS:
            return float(100.0 * np.clip(1.0 - (signal_energy - 8.0) / 30.0, 0.0, 1.0))
        return float(100.0 * np.clip((signal_energy - 5.0) / 23.0, 0.0, 1.0))

    @staticmethod
    def map_operational_decision(act_conf: float, state_conf: float, kin_cons: float) -> tuple:
        if kin_cons < 30.0 or act_conf < 38.0 or state_conf < 38.0:
            return (
                "HOLD / RE-SAMPLE",
                "Tahan keputusan otomatis & lakukan akuisisi ulang jendela sinyal karena ketidakpastian/anomali kinematik.",
            )
        if act_conf >= 75.0 and state_conf >= 70.0:
            return (
                "AUTO-EXECUTE",
                "Keyakinan sangat tinggi & konsisten; prediksi aktivitas aman dieksekusi langsung oleh sistem hilir.",
            )
        if act_conf >= 55.0 and state_conf >= 52.0:
            return (
                "ACCEPT WITH MONITORING",
                "Prediksi diterima secara kondisional dengan pemantauan konsistensi pada jendela waktu berikutnya.",
            )
        return (
            "VERIFY / RE-CHECK",
            "Terdapat ambiguitas antar aktivitas mirip atau fase transisi; disarankan verifikasi tambahan.",
        )

    def infer(self, max_prob: float, margin: float, kinematic_cons: float, return_details: bool = False) -> dict:
        max_prob = float(np.clip(max_prob, 0.0, 100.0))
        margin = float(np.clip(margin, 0.0, 100.0))
        kinematic_cons = float(np.clip(kinematic_cons, 0.0, 100.0))

        mu_p = {k: eval_mf(max_prob, v) for k, v in self.input_mfs["max_prob"].items()}
        mu_m = {k: eval_mf(margin, v) for k, v in self.input_mfs["margin"].items()}
        mu_k = {k: eval_mf(kinematic_cons, v) for k, v in self.input_mfs["kinematic_cons"].items()}

        agg_act = np.zeros_like(self.u)
        agg_state = np.zeros_like(self.u)
        fired_rules = []

        for rule in self.rules:
            alpha = min(mu_p[rule["max_prob"]], mu_m[rule["margin"]], mu_k[rule["kinematic_cons"]])
            if alpha > 1e-6:
                agg_act = np.maximum(agg_act, np.minimum(alpha, self._out_act_curves[rule["activity_conf"]]))
                agg_state = np.maximum(agg_state, np.minimum(alpha, self._out_state_curves[rule["state_conf"]]))
                if return_details:
                    fired_rules.append({
                        "rule_id": rule["rule_id"],
                        "alpha": round(float(alpha), 4),
                        "antecedent": f"P={rule['max_prob']} & Margin={rule['margin']} & Kin={rule['kinematic_cons']}",
                        "consequent": f"Act={rule['activity_conf']} | State={rule['state_conf']}",
                        "rationale": rule["rationale"],
                    })

        sum_act, sum_state = float(np.sum(agg_act)), float(np.sum(agg_state))
        c_act = float(np.sum(self.u * agg_act) / sum_act) if sum_act > 1e-9 else 50.0
        c_state = float(np.sum(self.u * agg_state) / sum_state) if sum_state > 1e-9 else 50.0
        decision_label, decision_desc = self.map_operational_decision(c_act, c_state, kinematic_cons)

        result = {
            "activity_confidence": c_act,
            "state_confidence": c_state,
            "operational_decision": decision_label,
            "decision_description": decision_desc,
            "rule_fired_count": len(fired_rules) if return_details else None,
        }
        if return_details:
            fired_rules.sort(key=lambda r: r["alpha"], reverse=True)
            result["fuzzification"] = {"max_prob": mu_p, "margin": mu_m, "kinematic_cons": mu_k}
            result["fired_rules"] = fired_rules
            result["agg_act_curve"] = agg_act
            result["agg_state_curve"] = agg_state
        return result


# ---------------------------------------------------------------------------
# 4. Cached Loaders (Data, Checkpoint Model A/B/C/D, Metrik JSON, Plots)
# ---------------------------------------------------------------------------
@st.cache_data
def load_json_safe(path):
    if path and os.path.exists(path):
        with open(path, "r", encoding="utf-8") as f:
            return json.load(f)
    return None


@st.cache_data
def load_csv_safe(path):
    if path and os.path.exists(path):
        return pd.read_csv(path)
    return None


@st.cache_data
def load_dataset_bundle():
    npz_full = resolve_file("preprocessed_har_data.npz", [W12_DIR, BASE_DIR])
    if npz_full:
        npz = np.load(npz_full, allow_pickle=True)
        return {
            "has_full_splits": True,
            "X_train": npz["X_train"],
            "y_train": npz["y_train"] - 1,
            "sub_train": npz["sub_train"],
            "X_val": npz["X_val"],
            "y_val": npz["y_val"] - 1,
            "sub_val": npz["sub_val"],
            "X_test": npz["X_test"],
            "y_test": npz["y_test"] - 1,
            "sub_test": npz["sub_test"],
            "activity_names": [str(a) for a in npz["activity_names"]],
            "feature_names": [str(f) for f in npz["feature_names"]],
            "source_label": "Full Subject-Wise Dataset (Train: 5,459 | Val: 1,893 | Test: 2,947)",
        }

    suite = resolve_file("sample_test_suite.npz", [W15_ART_DIR, BASE_DIR])
    if suite:
        npz = np.load(suite, allow_pickle=True)
        return {
            "has_full_splits": False,
            "X_test": npz["X_sample"],
            "y_test": npz["y_sample"] - 1,
            "activity_names": [str(a) for a in npz["activity_names"]],
            "feature_names": [str(f) for f in npz["feature_names"]],
            "source_label": "Stratified Test Suite (120 sampel, 20/kelas)",
        }
    return None


@st.cache_data
def load_raw_inertial_window(sample_subset="train", row_idx=0):
    """Membaca 1 jendela sinyal mentah 128 timesteps (total_acc, body_acc, body_gyro) jika tersedia."""
    folder = os.path.join(RAW_DATASET_DIR, sample_subset, "Inertial Signals")
    if not os.path.exists(folder):
        return None
    channels = {}
    for sig in ["total_acc_x", "total_acc_y", "total_acc_z", "body_acc_x", "body_acc_y", "body_acc_z", "body_gyro_x"]:
        fpath = os.path.join(folder, f"{sig}_{sample_subset}.txt")
        if not os.path.exists(fpath):
            return None
        with open(fpath, "r", encoding="utf-8") as f:
            for i, line in enumerate(f):
                if i == row_idx:
                    channels[sig] = np.array([float(v) for v in line.strip().split()], dtype=float)
                    break
    return channels if len(channels) == 7 else None


@st.cache_resource
def get_fis_engine():
    return MamdaniHARFuzzySystem()


@st.cache_resource
def load_all_models():
    """Memuat seluruh model neural network (Model A, B, C, D) ke CPU untuk simulasi multi-metode."""
    ckpt_candidates = {
        "Model A: Baseline CNN-LSTM": resolve_file("baseline_cnn_lstm.pt", [W12_DIR, BASE_DIR]),
        "Model B: GA + CNN-LSTM": resolve_file("model_b_ga_cnn_lstm.pt", [W13_DIR, BASE_DIR]),
        "Model C: PSO + CNN-LSTM": resolve_file("model_c_pso_cnn_lstm.pt", [W14_DIR, BASE_DIR]),
        "Model D: GA + PSO + CNN-LSTM": resolve_file("model_d_ga_pso_cnn_lstm.pt", [W14_DIR, W15_ART_DIR, BASE_DIR]),
    }

    loaded = {}
    for method_name, ckpt_path in ckpt_candidates.items():
        if ckpt_path and os.path.exists(ckpt_path):
            spec = METHOD_SPECS[method_name]
            ckpt = torch.load(ckpt_path, map_location="cpu", weights_only=False)
            cfg = ckpt.get("config", spec["default_cfg"])
            model = ConfigurableCNNLSTM(
                num_features=int(ckpt.get("num_features", spec["features"])),
                num_classes=int(ckpt.get("num_classes", 6)),
                cnn_filters=int(cfg.get("cnn_filters", 64)),
                kernel_size=int(cfg.get("kernel_size", 5)),
                lstm_units=int(cfg.get("lstm_units", 64)),
                dropout_rate=float(cfg.get("dropout_rate", 0.3)),
            )
            model.load_state_dict(ckpt["model_state_dict"])
            model.eval()
            loaded[method_name] = {
                "model": model,
                "config": cfg,
                "num_features": int(ckpt.get("num_features", spec["features"])),
                "path": ckpt_path,
            }
    return loaded


def find_plot(filename):
    return resolve_file(
        filename,
        [
            os.path.join(W15_DIR, "plots"),
            os.path.join(W15_ART_DIR, "plots"),
            os.path.join(W14_DIR, "plots"),
            os.path.join(W13_DIR, "plots"),
            os.path.join(W12_DIR, "plots"),
            BASE_DIR,
        ],
    )


def render_decision_banner(decision_label, description, title_prefix="Keputusan Operasional FIS"):
    css_map = {
        "AUTO-EXECUTE": "decision-box-exec",
        "ACCEPT WITH MONITORING": "decision-box-mon",
        "VERIFY / RE-CHECK": "decision-box-ver",
        "HOLD / RE-SAMPLE": "decision-box-hold",
    }
    cls = css_map.get(decision_label, "decision-box-mon")
    st.markdown(
        f'<div class="{cls}"><b>{title_prefix}: {decision_label}</b><br>{description}</div>',
        unsafe_allow_html=True,
    )


def run_method_inference_single(method_name, x_vec, models_dict, selected_indices, fis_engine, force_fis=False):
    """Menjalankan inferensi satu sampel untuk metode pilihan (A, B, C, D, atau E)."""
    spec = METHOD_SPECS[method_name]
    base_key = "Model D: GA + PSO + CNN-LSTM" if method_name.startswith("Model E") else method_name

    if base_key not in models_dict:
        return {"error": f"Checkpoint untuk {method_name} tidak ditemukan."}

    entry = models_dict[base_key]
    model = entry["model"]
    x_arr = np.asarray(x_vec, dtype=np.float32).ravel()

    if spec["uses_ga"]:
        if x_arr.shape[0] == 561:
            x_in = x_arr[selected_indices]
        elif x_arr.shape[0] == len(selected_indices):
            x_in = x_arr
        else:
            return {"error": f"Dimensi fitur {x_arr.shape[0]} tidak cocok (butuh 561 atau {len(selected_indices)})."}
    else:
        if x_arr.shape[0] != 561:
            return {"error": f"{spec['short']} membutuhkan 561 fitur penuh (input saat ini: {x_arr.shape[0]})."}
        x_in = x_arr

    t0 = time.perf_counter()
    with torch.no_grad():
        logits = model(torch.tensor(x_in.reshape(1, -1), dtype=torch.float32))
        probs = torch.softmax(logits, dim=1).numpy()[0]

    pred_idx = int(np.argmax(probs))
    sorted_p = np.sort(probs)
    max_prob = float(sorted_p[-1] * 100.0)
    margin = float((sorted_p[-1] - sorted_p[-2]) * 100.0)

    use_fis = spec["uses_fis"] or force_fis
    fis_detail = None
    energy, v1, v2 = fis_engine.compute_signal_energy_from_features(x_arr, selected_indices)
    kin_cons = fis_engine.compute_kinematic_consistency(pred_idx, energy)
    if use_fis:
        fis_detail = fis_engine.infer(max_prob, margin, kin_cons, return_details=True)

    latency_ms = (time.perf_counter() - t0) * 1000.0
    return {
        "method": method_name,
        "short": spec["short"],
        "features_used": len(x_in),
        "config": entry["config"],
        "probs": probs,
        "pred_idx": pred_idx,
        "pred_label": ACTIVITY_NAMES[pred_idx],
        "macro_state": "DINAMIS" if pred_idx in DYNAMIC_CLASS_IDS else "STATIS",
        "max_prob": max_prob,
        "margin": margin,
        "signal_energy": energy,
        "v_tBodyAccMag_std": v1,
        "v_fBodyAccMag_mean": v2,
        "kinematic_consistency": kin_cons,
        "fis_detail": fis_detail,
        "latency_ms": latency_ms,
    }


def run_method_inference_batch(method_name, X_mat, models_dict, selected_indices, fis_engine, force_fis=False):
    """Menjalankan inferensi batch CSV untuk satu metode pilihan."""
    spec = METHOD_SPECS[method_name]
    base_key = "Model D: GA + PSO + CNN-LSTM" if method_name.startswith("Model E") else method_name
    if base_key not in models_dict:
        raise FileNotFoundError(f"Checkpoint untuk {method_name} tidak ditemukan.")

    entry = models_dict[base_key]
    model = entry["model"]
    X_arr = np.asarray(X_mat, dtype=np.float32)
    if X_arr.ndim == 1:
        X_arr = X_arr.reshape(1, -1)

    if spec["uses_ga"]:
        if X_arr.shape[1] == 561:
            X_in = X_arr[:, selected_indices]
        elif X_arr.shape[1] == len(selected_indices):
            X_in = X_arr
        else:
            raise ValueError(f"Dimensi kolom ({X_arr.shape[1]}) harus 561 atau {len(selected_indices)}.")
    else:
        if X_arr.shape[1] != 561:
            raise ValueError(f"{spec['short']} memerlukan 561 fitur penuh (input: {X_arr.shape[1]} kolom).")
        X_in = X_arr

    t0 = time.perf_counter()
    probs_list = []
    with torch.no_grad():
        for i in range(0, len(X_in), 256):
            bx = torch.tensor(X_in[i : i + 256], dtype=torch.float32)
            probs_list.append(torch.softmax(model(bx), dim=1).numpy())
    probs = np.vstack(probs_list)

    preds = np.argmax(probs, axis=1)
    sorted_p = np.sort(probs, axis=1)
    max_probs = sorted_p[:, -1] * 100.0
    margins = (sorted_p[:, -1] - sorted_p[:, -2]) * 100.0

    use_fis = spec["uses_fis"] or force_fis
    energies, kin_list, act_confs, state_confs, decisions = [], [], [], [], []
    for idx in range(len(X_arr)):
        e, _, _ = fis_engine.compute_signal_energy_from_features(X_arr[idx], selected_indices)
        kc = fis_engine.compute_kinematic_consistency(int(preds[idx]), e)
        energies.append(e)
        kin_list.append(kc)
        if use_fis:
            fout = fis_engine.infer(max_probs[idx], margins[idx], kc, return_details=False)
            act_confs.append(fout["activity_confidence"])
            state_confs.append(fout["state_confidence"])
            decisions.append(fout["operational_decision"])
        else:
            act_confs.append(np.nan)
            state_confs.append(np.nan)
            decisions.append("-")

    elapsed_ms = (time.perf_counter() - t0) * 1000.0
    return {
        "method": method_name,
        "short": spec["short"],
        "pred_labels": [ACTIVITY_NAMES[int(i)] for i in preds],
        "pred_indices": preds,
        "max_prob": max_probs,
        "margin": margins,
        "signal_energy": np.array(energies),
        "kinematic_consistency": np.array(kin_list),
        "activity_confidence": np.array(act_confs),
        "state_confidence": np.array(state_confs),
        "operational_decision": decisions,
        "elapsed_ms": elapsed_ms,
    }


# ---------------------------------------------------------------------------
# 5. Memuat Semua Artefak & Model
# ---------------------------------------------------------------------------
comp_w14 = load_json_safe(resolve_file("model_comparison_w14.json", [W14_DIR, W15_ART_DIR, BASE_DIR]))
comp_w13 = load_json_safe(resolve_file("model_comparison_w13.json", [W13_DIR, BASE_DIR]))
pso_data = load_json_safe(resolve_file("pso_results.json", [W14_DIR, W15_ART_DIR, BASE_DIR]))
ga_data = load_json_safe(resolve_file("ga_results.json", [W13_DIR, W15_ART_DIR, BASE_DIR]))
base_data = load_json_safe(resolve_file("baseline_metrics.json", [W12_DIR, W15_ART_DIR, BASE_DIR]))
fuzzy_eval = load_json_safe(resolve_file("fuzzy_evaluation_w15.json", [W15_DIR, BASE_DIR]))
df_rules = load_csv_safe(resolve_file("fuzzy_rules_table.csv", [W15_DIR, BASE_DIR]))
df_ga_feats = load_csv_safe(resolve_file("ga_selected_features.csv", [W13_DIR, W15_ART_DIR, BASE_DIR]))
sample_csv_path = resolve_file("sample_har_test_5samples.csv", [W15_ART_DIR, BASE_DIR])

data_bundle = load_dataset_bundle()
fis_engine = get_fis_engine()
models_dict = load_all_models()

selected_indices = (
    comp_w14["selected_indices"]
    if (comp_w14 and "selected_indices" in comp_w14)
    else (comp_w13["selected_indices"] if (comp_w13 and "selected_indices" in comp_w13) else DEFAULT_GA_INDICES)
)


# ---------------------------------------------------------------------------
# 6. Sidebar Navigasi Terpadu (W12 s.d. W16)
# ---------------------------------------------------------------------------
st.sidebar.markdown(
    """
<div style="background:#002B5B;color:#fff;padding:14px;border-radius:8px;text-align:center;margin-bottom:12px;">
    <div style="font-size:16px;font-weight:700;">ITK • TE2514031 (FINAL)</div>
    <div style="font-size:12px;opacity:0.9;">Hybrid AI W12–W16 • Kelompok 13</div>
</div>
""",
    unsafe_allow_html=True,
)

menu = st.sidebar.radio(
    "Navigasi Modul Sistem (W12–W16):",
    [
        "1. Overview & Roadmap (W12–W16)",
        "2. Dataset & Perhitungan Filter Data",
        "3. GA Feature Selection (W13)",
        "4. PSO Hyperparameter Tuning (W14)",
        "5. Neural Network Models A–D",
        "6. Fuzzy Inference System (W15)",
        "7. Simulasi Multi-Metode (A–E)",
        "8. Model Comparison & Final UAS",
    ],
)

st.sidebar.markdown("---")
avail_list = [METHOD_SPECS[k]["short"] for k in models_dict.keys()]
st.sidebar.success(f"Model Aktif ({len(avail_list)}/4 CNN-LSTM + Mamdani FIS): {', '.join(avail_list)}")
st.sidebar.caption("Dataset: UCI HAR ID 240 • Zero Data Leakage")


# ===========================================================================
# MODUL 1: OVERVIEW & ROADMAP (W12-W16)
# ===========================================================================
if menu == "1. Overview & Roadmap (W12–W16)":
    st.markdown('<div class="main-header">Human Activity Recognition from Smartphone Sensors</div>', unsafe_allow_html=True)
    st.markdown(
        '<div class="sub-header">Dashboard Terintegrasi FINAL (Minggu 12–16): Data Filtering + GA + PSO + CNN-LSTM + Mamdani FIS</div>',
        unsafe_allow_html=True,
    )

    st.markdown(
        """
<div class="hero-banner">
<b>Ringkasan Sistem Akhir (Kelompok 13):</b> Menggabungkan pemrosesan sinyal sensor smartphone bebas <i>data leakage</i> (W12), reduksi 561 → 250 fitur via <b>Genetic Algorithm</b> (W13), optimasi 5 hyperparameter arsitektur 1D-CNN-LSTM via <b>Particle Swarm Optimization</b> (W14), lapisan pendukung keputusan <b>Mamdani Fuzzy Inference System</b> dengan 27 aturan (W15), serta <b>Simulator Multi-Metode</b> interaktif untuk demonstrasi UAS (W16).
</div>
""",
        unsafe_allow_html=True,
    )

    col1, col2 = st.columns([1.65, 1.35])
    with col1:
        st.markdown("### Alur Pipeline Terintegrasi (W12 → W16)")
        st.code(
            "Raw 50 Hz Smartphone Signals (Acc + Gyro, 30 Subjek)\n"
            "  ├─▶ [W12 Filter 1] Noise Filter (Median + Butterworth 20 Hz & 0.3 Hz) + Window 128\n"
            "  ├─▶ [W12 Filter 2] Subject-Wise Split (16 Train: 5,459 | 5 Val: 1,893 | 9 Test: 2,947)\n"
            "  ├─▶ [W13 Filter 3] Genetic Algorithm -> 250 Fitur Kunci (-55.44% Dimensi)\n"
            "  ├─▶ [W14 Tuning]   PSO (6 Partikel x 5 Iter) -> filters=96, k=5, lstm=76, drop=0.45\n"
            "  ├─▶ [W12-W14 NN]   Model A (Baseline), B (GA), C (PSO), D (GA+PSO) -> 6 Softmax Probs\n"
            "  └─▶ [W15-W16 FIS]  Mamdani FIS (27 Rules + Kinematik) -> Model E & Multi-Method Sim",
            language="text",
        )

        st.markdown("### Rekapitulasi Progress Mingguan (W12 s.d. W16)")
        df_roadmap = pd.DataFrame([
            {"Minggu": "W12", "Milestone": "EDA, Signal/Leakage Filter & Baseline", "Metode Utama": "Subject-Wise Split + Model A (CNN-LSTM)", "Capaian Kunci": "0 leakage, 561 fitur, Test Acc 87.95%"},
            {"Minggu": "W13", "Milestone": "Seleksi Fitur Evolusioner", "Metode Utama": "Multi-Seed GA (Ridge Surrogate) + Model B", "Capaian Kunci": "561 -> 250 fitur (-55.44%), Fitness 0.9125"},
            {"Minggu": "W14", "Milestone": "Tuning Hyperparameter & Ablation", "Metode Utama": "PSO 5D + Model C & Model D", "Capaian Kunci": "gbest Val F1 86.15%, Model D 83.34% (250 fitur)"},
            {"Minggu": "W15", "Milestone": "Decision Support & Deployment", "Metode Utama": "Mamdani FIS (27 Rules) + Model E", "Capaian Kunci": "100% Grid Coverage, 96.67% Akurasi AUTO-EXECUTE"},
            {"Minggu": "W16", "Milestone": "Finalisasi UAS & Multi-Method Sim", "Metode Utama": "Single-File App & Master Notebook", "Capaian Kunci": "Simulasi bebas pilih metode A–E & kalkulator filter"},
        ])
        st.dataframe(df_roadmap, width="stretch", hide_index=True)

    with col2:
        st.markdown("### Metrik Kunci Sistem Akhir")
        k1, k2 = st.columns(2)
        k1.metric("Reduksi Fitur GA", "250 / 561", "-55.44%")
        k2.metric("Akurasi Model A", f"{comp_w14['model_a']['accuracy']*100:.2f}%" if comp_w14 else "87.95%")
        k3, k4 = st.columns(2)
        k3.metric("Akurasi Model D", f"{comp_w14['model_d']['accuracy']*100:.2f}%" if comp_w14 else "83.34%")
        k4.metric("Reliabilitas Model E", "96.67%", "Tier AUTO-EXECUTE")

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
* Dataset: UCI ML Repository ID 240
"""
        )


# ===========================================================================
# MODUL 2: DATASET EXPLORER & PERHITUNGAN FILTER DATA SEBELUMNYA
# ===========================================================================
elif menu == "2. Dataset & Perhitungan Filter Data":
    st.markdown('<div class="main-header">Dataset Explorer & Perhitungan Filtering Data (W12–W13)</div>', unsafe_allow_html=True)
    st.markdown(
        '<div class="sub-header">Seluruh Perhitungan Matematis yang Digunakan untuk Memfilter Sinyal, Partisi Subjek, dan Fitur Sebelum Pemodelan</div>',
        unsafe_allow_html=True,
    )

    tab_leak, tab_sig, tab_ga_calc = st.tabs([
        "A. Filter Integritas & Subject-Wise Split",
        "B. Perhitungan Filter Sinyal Sensor (50 Hz)",
        "C. Perhitungan Filter Fitur GA (561 → 250) & Eksplorasi Data",
    ])

    with tab_leak:
        c1, c2, c3, c4 = st.columns(4)
        c1.metric("Training Set (16 Subjek)", "5,459 Sampel")
        c2.metric("Validation Set (5 Subjek)", "1,893 Sampel")
        c3.metric("Isolated Test Set (9 Subjek)", "2,947 Sampel")
        c4.metric("Missing Values / Overlap", "0 / 0")

        st.markdown(
            """
<div class="formula-card">
<b>Perhitungan Partisi & Pencegahan Data Leakage (W12 <code>eda_and_preprocessing.py</code>):</b><br>
1. <b>Verifikasi Zero-Overlap Subjek:</b> $S_{\\text{train\\_full}} \\cap S_{\\text{test}} = \\emptyset$ (21 subjek latih vs 9 subjek uji).<br>
2. <b>Masking Subject-Wise Validation:</b> $S_{\\text{val}} = \\{21, 27, 28, 29, 30\\}$, sehingga:<br>
   • $\\text{mask}_{\\text{val}} = \\mathbb{I}(s_i \\in S_{\\text{val}}) \\implies N_{\\text{val}} = 1{,}893$ sampel (5 subjek).<br>
   • $\\text{mask}_{\\text{train}} = \\neg \\text{mask}_{\\text{val}} \\implies N_{\\text{train}} = 7{,}352 - 1{,}893 = 5{,}459$ sampel (16 subjek).<br>
   • $N_{\\text{test}} = 2{,}947$ sampel (9 subjek terisolasi; rasio total $53.0\\% : 18.4\\% : 28.6\\%$).<br>
3. <b>Label Shifting Filter:</b> $y_{\\text{idx}} = y_{\\text{raw}} - 1 \\in \\{0, 1, 2, 3, 4, 5\\}$ agar kompatibel dengan <code>CrossEntropyLoss</code> PyTorch.
</div>
""",
            unsafe_allow_html=True,
        )

        col_a, col_b = st.columns(2)
        with col_a:
            p_dist = find_plot("eda_class_distribution.png")
            if p_dist:
                st.image(p_dist, caption="Distribusi 6 Kelas Aktivitas pada Train, Val, dan Test", width="stretch")
        with col_b:
            p_sig = find_plot("eda_sensor_signals.png")
            if p_sig:
                st.image(p_sig, caption="Profil Sinyal Akselerasi: Walking (Dinamis) vs Sitting (Statis)", width="stretch")

        df_cls = pd.DataFrame([
            {"ID": 1, "Aktivitas": "WALKING", "Kategori": "Dinamis", "Train (16 Subjek)": 925, "Val (5 Subjek)": 301, "Test (9 Subjek)": 496, "Total": 1722},
            {"ID": 2, "Aktivitas": "WALKING_UPSTAIRS", "Kategori": "Dinamis", "Train (16 Subjek)": 798, "Val (5 Subjek)": 275, "Test (9 Subjek)": 471, "Total": 1544},
            {"ID": 3, "Aktivitas": "WALKING_DOWNSTAIRS", "Kategori": "Dinamis", "Train (16 Subjek)": 727, "Val (5 Subjek)": 259, "Test (9 Subjek)": 420, "Total": 1406},
            {"ID": 4, "Aktivitas": "SITTING", "Kategori": "Statis", "Train (16 Subjek)": 958, "Val (5 Subjek)": 328, "Test (9 Subjek)": 491, "Total": 1777},
            {"ID": 5, "Aktivitas": "STANDING", "Kategori": "Statis", "Train (16 Subjek)": 1009, "Val (5 Subjek)": 365, "Test (9 Subjek)": 532, "Total": 1906},
            {"ID": 6, "Aktivitas": "LAYING", "Kategori": "Statis", "Train (16 Subjek)": 1042, "Val (5 Subjek)": 365, "Test (9 Subjek)": 537, "Total": 1944},
        ])
        st.dataframe(df_cls, width="stretch", hide_index=True)

    with tab_sig:
        st.markdown("### Rumus Pemfilteran Sinyal Inersial Mentah (UCI HAR Pre-Engineering)")
        c_f1, c_f2 = st.columns(2)
        with c_f1:
            st.markdown("**1. Median Filter & Butterworth Low-Pass ($f_c = 20\\text{ Hz}$)**")
            st.latex(r"|H(j\omega)|^2 = \frac{1}{1 + \left(\frac{\omega}{\omega_c}\right)^{2n}}, \quad n=3,\ f_c = 20\text{ Hz},\ f_s = 50\text{ Hz}")
            st.markdown("Menghilangkan *high-frequency sensor noise* di atas 20 Hz karena gerak manusia umumnya berada di bawah 15 Hz.")

            st.markdown("**2. Pemisahan Gravitasi & Gerak Tubuh ($f_c = 0.3\\text{ Hz}$)**")
            st.latex(r"a_{\text{body}}(t) = a_{\text{total}}(t) - a_{\text{gravity}}(t)")
            st.markdown("Komponen gravitasi berfrekuensi rendah diekstrak dengan Butterworth low-pass $f_c = 0.3\\text{ Hz}$.")

        with c_f2:
            st.markdown("**3. Sliding Window 50% Overlap & Derivasi Jerk + Magnitude**")
            st.latex(r"N = f_s \cdot T = 50 \times 2.56 = 128\text{ sampel/window}, \quad \Delta_{\text{step}} = 64\text{ sampel}")
            st.latex(r"\text{Jerk}(t) = \frac{a(t) - a(t - \Delta t)}{\Delta t}, \quad \|\mathbf{v}\|_2 = \sqrt{v_x^2 + v_y^2 + v_z^2}")

            st.markdown("**4. Transformasi FFT & Normalisasi Bounded $[-1, 1]$**")
            st.latex(r"X[k] = \sum_{n=0}^{127} x[n] e^{-j \frac{2\pi k n}{128}}, \quad x_{\text{norm}} = 2 \cdot \frac{x - x_{\min}}{x_{\max} - x_{\min}} - 1")

        st.markdown("---")
        st.markdown("### Kalkulator & Visualisasi Simulasi Filter Sinyal (128 Timestep)")
        fc1, fc2, fc3 = st.columns(3)
        win_row = fc1.number_input("Indeks Jendela Data Train (0 s.d. 1000):", min_value=0, max_value=1000, value=0, step=1)
        ma_k = fc2.slider("Lebar Filter Low-Pass Moving Average (k titik):", min_value=1, max_value=25, value=5, step=2)
        noise_amp = fc3.slider("Tambahkan Noise Uji (g):", min_value=0.0, max_value=0.5, value=0.08, step=0.02)

        raw_ch = load_raw_inertial_window("train", int(win_row))
        t_axis = np.arange(128) / 50.0
        if raw_ch is not None:
            sig_total_x = raw_ch["total_acc_x"]
            sig_body_x_ref = raw_ch["body_acc_x"]
            sig_source = f"Sinyal Nyata UCI HAR Train Row #{win_row}"
        else:
            sig_body_x_ref = 0.35 * np.sin(2 * np.pi * 1.8 * t_axis) + 0.12 * np.sin(2 * np.pi * 4.2 * t_axis)
            sig_total_x = 0.98 + sig_body_x_ref
            sig_source = "Sinyal Sintetis 50 Hz (Fallback karena folder raw Inertial Signals tidak ditemukan)"

        rng_sig = np.random.default_rng(42)
        noisy_sig = sig_total_x + rng_sig.normal(0.0, noise_amp, size=len(sig_total_x))
        kernel = np.ones(ma_k) / ma_k
        filtered_lowpass = np.convolve(noisy_sig, kernel, mode="same")
        # Estimasi komponen gravitasi sangat lambat (window besar ~0.3 Hz proxy)
        grav_k = 31
        grav_est = np.convolve(np.pad(filtered_lowpass, grav_k // 2, mode="edge"), np.ones(grav_k) / grav_k, mode="valid")[:128]
        body_est = filtered_lowpass - grav_est

        var_noisy = float(np.var(noisy_sig - sig_total_x)) if noise_amp > 0 else float(np.var(noisy_sig))
        var_after = float(np.var(filtered_lowpass - sig_total_x))
        noise_red_pct = (1.0 - var_after / (var_noisy + 1e-9)) * 100.0 if noise_amp > 0 else 0.0
        norm_body = 2.0 * (body_est - body_est.min()) / (body_est.max() - body_est.min() + 1e-9) - 1.0

        st.caption(f"Sumber Sinyal: **{sig_source}**")
        sm1, sm2, sm3, sm4 = st.columns(4)
        sm1.metric("Mean Total Acc (X)", f"{np.mean(sig_total_x):.4f} g")
        sm2.metric("Estimasi Komponen Gravitasi", f"{np.mean(grav_est):.4f} g")
        sm3.metric("Reduksi Varians Noise", f"{noise_red_pct:.1f}%")
        sm4.metric("Rentang Normalisasi Body", f"[{norm_body.min():.2f}, {norm_body.max():.2f}]")

        fig_s, (ax_s1, ax_s2) = plt.subplots(1, 2, figsize=(12, 3.6))
        ax_s1.plot(t_axis, noisy_sig, color="#CBD5E1", linewidth=1.2, label="Total Acc + Noise")
        ax_s1.plot(t_axis, filtered_lowpass, color="#1F4E79", linewidth=2.0, label=f"Low-Pass Filtered (k={ma_k})")
        ax_s1.plot(t_axis, grav_est, color="#E67E22", linestyle="--", linewidth=1.8, label="Gravity Est. (~0.3 Hz)")
        ax_s1.set_title("Tahap 1: Denoising & Pemisahan Gravitasi", fontweight="bold")
        ax_s1.set_xlabel("Waktu (detik, 50 Hz)")
        ax_s1.set_ylabel("Akselerasi (g)")
        ax_s1.grid(True, linestyle="--", alpha=0.4)
        ax_s1.legend(fontsize=8)

        ax_s2.plot(t_axis, sig_body_x_ref, color="#1E8449", linewidth=1.8, label="Body Acc Referensi (UCI)")
        ax_s2.plot(t_axis, body_est, color="#C0392B", linestyle=":", linewidth=2.0, label="Hasil Filter: Total - Gravity")
        ax_s2.set_title("Tahap 2: Sinyal Body Acceleration Hasil Filter", fontweight="bold")
        ax_s2.set_xlabel("Waktu (detik)")
        ax_s2.set_ylabel("Body Acc (g)")
        ax_s2.grid(True, linestyle="--", alpha=0.4)
        ax_s2.legend(fontsize=8)
        plt.tight_layout()
        st.pyplot(fig_s)
        plt.close(fig_s)

    with tab_ga_calc:
        st.markdown("### Perhitungan Filter Dimensi Fitur dengan Genetic Algorithm (561 → 250)")
        st.latex(r"\text{Fitness}(c) = \alpha \cdot \text{Akurasi}_{\text{val}}(c) + (1 - \alpha) \cdot \left(1 - \frac{\sum_{j=1}^{561} c_j}{561}\right)")

        st.markdown(
            """
<div class="formula-card">
<b>Pembuktian Perhitungan Numerik pada Kromosom Terbaik (Seed 123, Minggu 13):</b><br>
• Parameter GA: $\\alpha = 0.85$, Populasi $= 20$, Generasi $= 8$, Surrogate Evaluator $= \\text{RidgeClassifier}(\\alpha=1.0)$.<br>
• Jumlah Fitur Lolos Filter ($k = \\sum c_j$) $= 250$ fitur (311 fitur redundan dibuang).<br>
• Parsimony / Rasio Reduksi $= 1 - \\frac{250}{561} = 0.554367$ (**55.44%** reduksi dimensi).<br>
• Akurasi Validasi Surrogate $= 0.975700$ (**97.57%** pada 1,893 sampel validasi).<br>
• Skor Fitness Akhir $= 0.85 \\times 0.975700 + 0.15 \\times 0.554367 = 0.829345 + 0.083155 = \\mathbf{0.912500}$.
</div>
""",
            unsafe_allow_html=True,
        )

        st.markdown("#### Kalkulator Sensitivitas Bobot Filter $\\alpha$ vs Jumlah Fitur")
        kc1, kc2, kc3 = st.columns(3)
        calc_alpha = kc1.slider("Bobot Akurasi (α):", 0.50, 0.99, 0.85, 0.01)
        calc_k = kc2.slider("Jumlah Fitur Terpilih (k):", 50, 561, len(selected_indices), 1)
        calc_acc = kc3.slider("Akurasi Validasi (%):", 60.0, 99.5, 97.57, 0.1)

        parsimony = 1.0 - calc_k / 561.0
        fitness_calc = calc_alpha * (calc_acc / 100.0) + (1.0 - calc_alpha) * parsimony
        m1, m2, m3 = st.columns(3)
        m1.metric("Rasio Reduksi Fitur", f"{parsimony * 100:.2f}%", f"-{561 - calc_k} fitur")
        m2.metric("Kontribusi Akurasi (α·Acc)", f"{calc_alpha * (calc_acc / 100.0):.4f}")
        m3.metric("Skor Fitness GA Total", f"{fitness_calc:.4f}")

        if data_bundle is not None:
            st.markdown("---")
            st.markdown("#### Eksplorasi & Filter Data Empiris Sebelum vs Sesudah GA")
            f_col1, f_col2, f_col3 = st.columns(3)
            avail_splits = ["Test Set (Isolated)"]
            if data_bundle.get("has_full_splits"):
                avail_splits = ["Train Set (16 Subjek)", "Validation Set (5 Subjek)", "Test Set (Isolated)"]
            split_choice = f_col1.selectbox("Filter Partisi Data:", avail_splits)
            act_choice = f_col2.selectbox("Filter Kelas Aktivitas:", ["Semua Kelas"] + ACTIVITY_NAMES)
            feat_scope = f_col3.selectbox("Filter Ruang Fitur:", ["Semua 561 Fitur", "Hanya 250 Fitur Lolos GA", "Hanya 311 Fitur Dieliminasi GA"])

            if split_choice.startswith("Train"):
                X_sub, y_sub = data_bundle["X_train"], data_bundle["y_train"]
            elif split_choice.startswith("Val"):
                X_sub, y_sub = data_bundle["X_val"], data_bundle["y_val"]
            else:
                X_sub, y_sub = data_bundle["X_test"], data_bundle["y_test"]

            if act_choice != "Semua Kelas":
                cls_id = ACTIVITY_NAMES.index(act_choice)
                mask_y = y_sub == cls_id
                X_sub = X_sub[mask_y]

            dropped_indices = [i for i in range(561) if i not in set(selected_indices)]
            if feat_scope.startswith("Hanya 250"):
                cols_idx = selected_indices
            elif feat_scope.startswith("Hanya 311"):
                cols_idx = dropped_indices
            else:
                cols_idx = list(range(561))

            X_filtered = X_sub[:, cols_idx]
            mean_val = float(np.mean(X_filtered))
            std_val = float(np.std(X_filtered))
            mean_abs_energy = float(np.mean(X_filtered ** 2))
            mean_feat_var = float(np.mean(np.var(X_filtered, axis=0)))

            st1, st2, st3, st4 = st.columns(4)
            st1.metric("Jumlah Sampel Terfilter", f"{X_filtered.shape[0]:,}")
            st2.metric("Jumlah Dimensi Fitur", f"{X_filtered.shape[1]}")
            st3.metric("Mean ± Std Nilai Fitur", f"{mean_val:.4f} ± {std_val:.4f}")
            st4.metric("Rata-rata Varians & Energi", f"{mean_feat_var:.4f} | E={mean_abs_energy:.4f}")

            if df_ga_feats is not None:
                st.caption("Perbandingan Varians Rata-rata pada Data Terfilter: Fitur Terpilih GA vs Dieliminasi")
                var_kept = float(np.mean(np.var(X_sub[:, selected_indices], axis=0)))
                var_drop = float(np.mean(np.var(X_sub[:, dropped_indices], axis=0)))
                comp_var_df = pd.DataFrame([
                    {"Subset Fitur": "Sebelum Filter (561 Fitur)", "Jumlah Fitur": 561, "Mean Varians": round(float(np.mean(np.var(X_sub, axis=0))), 5), "Mean L2-Norm/Sampel": round(float(np.mean(np.linalg.norm(X_sub, axis=1))), 3)},
                    {"Subset Fitur": "Lolos Filter GA (250 Fitur)", "Jumlah Fitur": len(selected_indices), "Mean Varians": round(var_kept, 5), "Mean L2-Norm/Sampel": round(float(np.mean(np.linalg.norm(X_sub[:, selected_indices], axis=1))), 3)},
                    {"Subset Fitur": "Dibuang Filter GA (311 Fitur)", "Jumlah Fitur": len(dropped_indices), "Mean Varians": round(var_drop, 5), "Mean L2-Norm/Sampel": round(float(np.mean(np.linalg.norm(X_sub[:, dropped_indices], axis=1))), 3)},
                ])
                st.dataframe(comp_var_df, width="stretch", hide_index=True)


# ===========================================================================
# MODUL 3: GA OPTIMIZATION (W13)
# ===========================================================================
elif menu == "3. GA Feature Selection (W13)":
    st.markdown('<div class="main-header">Genetic Algorithm (GA) — Seleksi Fitur (Minggu 13)</div>', unsafe_allow_html=True)
    st.markdown('<div class="sub-header">Reduksi Dimensi Kromosom Biner 561-Bit Menjadi 250 Fitur Paling Informatif (-55.44%)</div>', unsafe_allow_html=True)

    c1, c2, c3, c4 = st.columns(4)
    c1.metric("Fitur Awal", "561 Fitur")
    c2.metric("Fitur Terpilih (Best Seed 123)", f"{len(selected_indices)} Fitur", "-55.44%")
    c3.metric("Best Fitness (Multi-Seed)", "0.9125")
    c4.metric("Best Surrogate Val Acc", "97.68%")

    st.latex(r"\text{Fitness}(c) = 0.85 \cdot \text{Akurasi}_{\text{val}}(c) + 0.15 \cdot \left(1 - \frac{\sum_{j=1}^{561} c_j}{561}\right)")

    col1, col2 = st.columns(2)
    with col1:
        p_gaconv = find_plot("ga_convergence_multiseed.png")
        if p_gaconv:
            st.image(p_gaconv, caption="Kurva Konvergensi Multi-Seed GA (Seed 42, 123, 999)", width="stretch")
    with col2:
        p_gared = find_plot("ga_feature_reduction_bar.png")
        if p_gared:
            st.image(p_gared, caption="Efisiensi Reduksi Dimensi Fitur oleh GA", width="stretch")

    if ga_data:
        st.markdown("### Statistik Eksperimen Multi-Seed GA (3 Independent Runs)")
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
        st.markdown("### Penjelajah 561 Fitur (Terpilih vs Dieliminasi)")
        col_g1, col_g2 = st.columns([1.0, 1.8])
        with col_g1:
            kept_df = df_ga_feats[df_ga_feats["Selected_by_GA"]]
            st.write("**Komposisi Fitur Terpilih per Sensor:**")
            st.bar_chart(kept_df["Sensor"].value_counts())
            st.write("**Komposisi per Domain:**")
            st.bar_chart(kept_df["Domain"].value_counts())
        with col_g2:
            q_stat = st.radio("Filter Status:", ["Semua (561)", "Hanya Terpilih (250)", "Hanya Dieliminasi (311)"], horizontal=True)
            q_txt = st.text_input("Cari nama fitur (mis. tBodyAccMag, Gyro, entropy):", "")
            view_df = df_ga_feats.copy()
            if q_stat.startswith("Hanya Terpilih"):
                view_df = view_df[view_df["Selected_by_GA"]]
            elif q_stat.startswith("Hanya Dieliminasi"):
                view_df = view_df[~view_df["Selected_by_GA"]]
            if q_txt:
                view_df = view_df[view_df["Feature_Name"].astype(str).str.contains(q_txt, case=False)]
            st.dataframe(view_df, width="stretch", height=340, hide_index=True)


# ===========================================================================
# MODUL 4: PSO OPTIMIZATION (W14)
# ===========================================================================
elif menu == "4. PSO Hyperparameter Tuning (W14)":
    st.markdown('<div class="main-header">Particle Swarm Optimization (PSO) — Tuning Hyperparameter (Minggu 14)</div>', unsafe_allow_html=True)
    st.markdown('<div class="sub-header">Eksplorasi Ruang Pencarian 5 Dimensi untuk Arsitektur CNN-LSTM Optimal</div>', unsafe_allow_html=True)

    st.latex(r"v_i^{(t+1)} = w v_i^{(t)} + c_1 r_1 \left(p_{\text{best}, i} - x_i^{(t)}\right) + c_2 r_2 \left(g_{\text{best}} - x_i^{(t)}\right), \quad x_i^{(t+1)} = \text{clip}\left(x_i^{(t)} + v_i^{(t+1)}\right)")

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
    with col1:
        p_psoconv = find_plot("pso_convergence_gbest.png")
        if p_psoconv:
            st.image(p_psoconv, caption="Kurva Konvergensi gbest PSO (5 Iterasi x 6 Partikel)", width="stretch")
    with col2:
        p_psotraj = find_plot("pso_particle_trajectories.png")
        if p_psotraj:
            st.image(p_psotraj, caption="Trajektori Eksplorasi Partikel pada Ruang Hyperparameter", width="stretch")

    st.markdown("### Spesifikasi Ruang Pencarian & Log Iterasi Swarm")
    st.dataframe(
        pd.DataFrame([
            {"Hyperparameter": "cnn_filters", "Rentang Pencarian": "[32, 112] (int)", "Default (A/B)": "64", "Optimal PSO (C/D)": "96"},
            {"Hyperparameter": "kernel_size", "Rentang Pencarian": "{3, 5, 7} (ganjil)", "Default (A/B)": "5", "Optimal PSO (C/D)": "5"},
            {"Hyperparameter": "lstm_units", "Rentang Pencarian": "[32, 112] (int)", "Default (A/B)": "64", "Optimal PSO (C/D)": "76"},
            {"Hyperparameter": "dropout_rate", "Rentang Pencarian": "[0.10, 0.45]", "Default (A/B)": "0.30", "Optimal PSO (C/D)": "0.45"},
            {"Hyperparameter": "learning_rate", "Rentang Pencarian": "[0.0005, 0.0040]", "Default (A/B)": "0.00100", "Optimal PSO (C/D)": "0.00122"},
        ]),
        width="stretch",
        hide_index=True,
    )

    if pso_data and "history" in pso_data:
        with st.expander("Inspeksi Pergerakan Partikel per Iterasi"):
            it_sel = st.selectbox("Pilih Iterasi Swarm:", pso_data["history"]["iteration"])
            it_rows = []
            for p in pso_data["history"]["particle_positions"][it_sel - 1]:
                it_rows.append({
                    "Partikel": p["particle_id"],
                    **p["config"],
                    "Val F1 (%)": round(p["val_f1"] * 100, 2),
                    "Val Acc (%)": round(p["val_acc"] * 100, 2),
                })
            st.dataframe(pd.DataFrame(it_rows), width="stretch", hide_index=True)


# ===========================================================================
# MODUL 5: NEURAL NETWORK MODELS A-D
# ===========================================================================
elif menu == "5. Neural Network Models A–D":
    st.markdown('<div class="main-header">Neural Network: Evaluasi 1D-CNN-LSTM (Model A, B, C, D)</div>', unsafe_allow_html=True)
    st.markdown('<div class="sub-header">Ekstraksi Pola Spasial-Temporal pada Isolated Test Set (2,947 Sampel, 9 Subjek)</div>', unsafe_allow_html=True)

    if comp_w14:
        c1, c2, c3, c4 = st.columns(4)
        c1.metric("Model A (Baseline)", f"{comp_w14['model_a']['accuracy']*100:.2f}%", f"F1: {comp_w14['model_a']['f1_score']*100:.2f}%")
        c2.metric("Model B (GA+NN)", f"{comp_w14['model_b']['accuracy']*100:.2f}%", f"F1: {comp_w14['model_b']['f1_score']*100:.2f}%")
        c3.metric("Model C (PSO+NN)", f"{comp_w14['model_c']['accuracy']*100:.2f}%", f"F1: {comp_w14['model_c']['f1_score']*100:.2f}%")
        c4.metric("Model D (GA+PSO+NN)", f"{comp_w14['model_d']['accuracy']*100:.2f}%", f"F1: {comp_w14['model_d']['f1_score']*100:.2f}%")

    st.markdown("### Arsitektur Jaringan Model A–D")
    st.code(
        "Input Tensor (Batch, F)  [F=561 untuk Model A/C | F=250 untuk Model B/D]\n"
        "  └─▶ Conv1D(in=1, out=cnn_filters, kernel=5, padding=2) -> BatchNorm1d -> ReLU -> MaxPool1d(2)\n"
        "  └─▶ Permute (Batch, SeqLen=F//2, Channels=cnn_filters)\n"
        "  └─▶ LSTM(input=cnn_filters, hidden=lstm_units, layers=1) -> Last Hidden State\n"
        "  └─▶ Dropout(p=dropout_rate) -> Linear(lstm_units -> 6 Logits) -> Softmax Probabilities",
        language="text",
    )

    col1, col2 = st.columns(2)
    with col1:
        p_dcurve = find_plot("model_d_training_curves.png")
        if p_dcurve:
            st.image(p_dcurve, caption="Kurva Training & Validation Loss/Accuracy Model D (12 Epoch)", width="stretch")
    with col2:
        p_dcm = find_plot("model_d_confusion_matrix.png")
        if p_dcm:
            st.image(p_dcm, caption="Confusion Matrix Model D pada Isolated Test Set", width="stretch")

    st.markdown("### Confusion Matrix & Kurva Model Pembanding (A, B, C)")
    ca, cb, cc = st.columns(3)
    if find_plot("baseline_confusion_matrix.png"):
        ca.image(find_plot("baseline_confusion_matrix.png"), caption="Model A (Baseline, 561 Fitur)", width="stretch")
    if find_plot("model_b_confusion_matrix.png"):
        cb.image(find_plot("model_b_confusion_matrix.png"), caption="Model B (GA+NN, 250 Fitur)", width="stretch")
    if find_plot("model_c_confusion_matrix.png"):
        cc.image(find_plot("model_c_confusion_matrix.png"), caption="Model C (PSO+NN, 561 Fitur)", width="stretch")


# ===========================================================================
# MODUL 6: FUZZY INFERENCE SYSTEM (W15)
# ===========================================================================
elif menu == "6. Fuzzy Inference System (W15)":
    st.markdown('<div class="main-header">Mamdani Fuzzy Inference System (FIS Layer — Minggu 15)</div>', unsafe_allow_html=True)
    st.markdown('<div class="sub-header">Transformasi Probabilitas NN & Konsistensi Kinematik Menjadi Activity & State Confidence</div>', unsafe_allow_html=True)

    if fuzzy_eval:
        qa = fuzzy_eval["quality_assurance"]
        sep = fuzzy_eval["confidence_separation"]
        c1, c2, c3, c4 = st.columns(4)
        c1.metric("Total Aturan Mamdani", f"{qa['total_rules']} Rules")
        c2.metric("Cakupan Ruang (1,331 Grid)", f"{qa['coverage_pct']:.1f}%", "0 Dead Zones")
        c3.metric("Mean Conf. (Benar)", f"{sep['correct_mean_act_conf']:.2f}%")
        c4.metric("Mean Conf. (Salah)", f"{sep['incorrect_mean_act_conf']:.2f}%", f"Gap +{sep['correct_mean_act_conf']-sep['incorrect_mean_act_conf']:.1f}%")

    st.markdown(
        """
<div class="formula-card">
<b>Perhitungan Fitur Masukan FIS & Defuzzifikasi Centroid (<code>W15</code>):</b><br>
1. <b>Signal Energy ($E_{\\text{signal}}$):</b> $E_{\\text{signal}} = \\text{clip}\\left(\\frac{0.5(v_{201} + v_{502}) + 1.0}{2.0} \\times 100,\\ 0,\\ 100\\right)$ dengan $v_{201}=\\text{tBodyAccMag-std()}$ & $v_{502}=\\text{fBodyAccMag-mean()}$.<br>
2. <b>Kinematic Consistency ($K_{\\text{cons}}$):</b><br>
   • Kelas Statis (Sitting, Standing, Laying): $K_{\\text{cons}} = 100 \\cdot \\text{clip}\\left(1 - \\frac{E_{\\text{signal}} - 8}{30},\\ 0,\\ 1\\right)$<br>
   • Kelas Dinamis (Walking, Upstairs, Downstairs): $K_{\\text{cons}} = 100 \\cdot \\text{clip}\\left(\\frac{E_{\\text{signal}} - 5}{23},\\ 0,\\ 1\\right)$<br>
3. <b>Defuzzifikasi Centroid (CoA, 1.001 titik):</b> $C = \\frac{\\sum_{i} u_i \\cdot \\mu_{\\text{agg}}(u_i)}{\\sum_{i} \\mu_{\\text{agg}}(u_i)}$
</div>
""",
        unsafe_allow_html=True,
    )

    tab_mf, tab_sim, tab_rules, tab_qa = st.tabs([
        "1. Fungsi Keanggotaan & Surface",
        "2. Simulator Interaktif Mamdani",
        "3. Tabel 27 Aturan Lengkap",
        "4. Quality Assurance & Skenario Ekstrem",
    ])

    with tab_mf:
        p_mf = find_plot("fis_membership_functions.png")
        p_sf = find_plot("fis_control_surface.png")
        if p_mf:
            st.image(p_mf, caption="Fungsi Keanggotaan 3 Variabel Input dan 2 Variabel Output Mamdani FIS", width="stretch")
        if p_sf:
            st.image(p_sf, caption="Control Surface: Max Probability & Margin pada Konsistensi Tinggi vs Konflik", width="stretch")

    with tab_sim:
        sc1, sc2, sc3 = st.columns(3)
        in_pmax = sc1.slider("Max Probability Model (%)", 0.0, 100.0, 82.0, 1.0)
        in_margin = sc2.slider("Probability Margin P1-P2 (%)", 0.0, 100.0, 65.0, 1.0)
        in_kin = sc3.slider("Kinematic Consistency (%)", 0.0, 100.0, 90.0, 1.0)

        sim_res = fis_engine.infer(in_pmax, in_margin, in_kin, return_details=True)
        m1, m2, m3 = st.columns(3)
        m1.metric("Activity Confidence", f"{sim_res['activity_confidence']:.2f}%")
        m2.metric("State Confidence", f"{sim_res['state_confidence']:.2f}%")
        m3.metric("Aturan Aktif", f"{sim_res['rule_fired_count']} Aturan")
        render_decision_banner(sim_res["operational_decision"], sim_res["decision_description"])

        fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(12, 3.5))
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
            st.dataframe(pd.DataFrame(sim_res["fired_rules"]), width="stretch", hide_index=True)

    with tab_rules:
        rules_df_show = df_rules if df_rules is not None else pd.DataFrame(fis_engine.rules)
        st.dataframe(rules_df_show, width="stretch", hide_index=True, height=450)

    with tab_qa:
        if fuzzy_eval:
            st.dataframe(pd.DataFrame(fuzzy_eval["quality_assurance"]["extreme_scenarios"]), width="stretch", hide_index=True)
            st.success("Hasil QA: Monotonicity Violations = 0 | Grid Coverage = 100.00% | Seluruh skenario ekstrem menghasilkan keputusan logis.")


# ===========================================================================
# MODUL 7: SIMULASI MULTI-METODE (CORE FINAL REQUIREMENT)
# ===========================================================================
elif menu == "7. Simulasi Multi-Metode (A–E)":
    st.markdown('<div class="main-header">Simulasi & Inferensi Multi-Metode (Model A s.d. E)</div>', unsafe_allow_html=True)
    st.markdown(
        '<div class="sub-header">Pilih Metode AI yang Ingin Disimulasikan & Bandingkan Hasil Prediksi, Transformasi Filter Data, serta Keputusan Fuzzy Secara Langsung</div>',
        unsafe_allow_html=True,
    )

    all_method_names = list(METHOD_SPECS.keys())
    avail_methods = [
        m for m in all_method_names
        if (("Model D: GA + PSO + CNN-LSTM" if m.startswith("Model E") else m) in models_dict)
    ]

    if not avail_methods:
        st.error("Tidak ada checkpoint model (.pt) yang berhasil dimuat.")
    else:
        st.markdown("### 1. Panel Pemilihan Metode Simulasi")
        preset_col1, preset_col2, preset_col3, preset_col4 = st.columns(4)
        if "sim_selected_methods" not in st.session_state:
            st.session_state.sim_selected_methods = avail_methods

        if preset_col1.button("Pilih Semua (A–E)", width="stretch"):
            st.session_state.sim_selected_methods = avail_methods
        if preset_col2.button("Bandingkan GA vs Non-GA (A, B, D)", width="stretch"):
            st.session_state.sim_selected_methods = [
                m for m in avail_methods if any(x in m for x in ["Model A", "Model B", "Model D"])
            ]
        if preset_col3.button("Hanya Hybrid Terbaik (D & E)", width="stretch"):
            st.session_state.sim_selected_methods = [
                m for m in avail_methods if any(x in m for x in ["Model D", "Model E"])
            ]
        if preset_col4.button("Model D vs Baseline A", width="stretch"):
            st.session_state.sim_selected_methods = [
                m for m in avail_methods if any(x in m for x in ["Model A", "Model D"])
            ]

        chosen_methods = st.multiselect(
            "Pilih satu atau beberapa metode untuk dijalankan pada simulasi:",
            options=avail_methods,
            key="sim_selected_methods",
        )
        apply_fis_all = st.checkbox(
            "Terapkan lapisan Mamdani FIS (Signal Energy + Kinematic Consistency + Centroid) pada semua metode terpilih",
            value=True,
        )

        if not chosen_methods:
            st.warning("Silakan pilih minimal satu metode pada panel di atas.")
        else:
            with st.expander("Ringkasan Metode yang Sedang Aktif"):
                st.dataframe(
                    pd.DataFrame([
                        {
                            "Metode": METHOD_SPECS[m]["short"],
                            "Filter GA": "Ya (250 Fitur)" if METHOD_SPECS[m]["uses_ga"] else "Tidak (561 Fitur)",
                            "Tuning PSO": "Ya (96/5/76/0.45)" if METHOD_SPECS[m]["uses_pso"] else "Default (64/5/64/0.30)",
                            "Mamdani FIS": "Ya" if (METHOD_SPECS[m]["uses_fis"] or apply_fis_all) else "Tidak",
                            "Deskripsi": METHOD_SPECS[m]["desc"],
                        }
                        for m in chosen_methods
                    ]),
                    width="stretch",
                    hide_index=True,
                )

            tab_s1, tab_s2, tab_s3 = st.tabs([
                "A. Simulasi Sampel Test Set (Multi-Metode)",
                "B. Upload File CSV (Batch Multi-Metode)",
                "C. Simulasi Gangguan Sinyal (What-If Noise & FIS)",
            ])

            # ---------------------------------------------------------------
            # SUB-TAB A: SIMULASI SAMPEL NYATA TEST SET
            # ---------------------------------------------------------------
            with tab_s1:
                if data_bundle is None:
                    st.warning("Dataset uji tidak ditemukan.")
                else:
                    X_ts = data_bundle["X_test"]
                    y_ts = data_bundle["y_test"]
                    st.caption(f"Sumber data uji: **{data_bundle['source_label']}**")

                    f_act = st.selectbox("Filter Sampel berdasarkan Aktivitas Aktual:", ["Semua Aktivitas"] + ACTIVITY_NAMES)
                    if f_act == "Semua Aktivitas":
                        pool_indices = np.arange(len(X_ts))
                    else:
                        pool_indices = np.where(y_ts == ACTIVITY_NAMES.index(f_act))[0]

                    if "sim_sample_idx" not in st.session_state or st.session_state.sim_sample_idx not in pool_indices:
                        st.session_state.sim_sample_idx = int(pool_indices[0])

                    bcol1, bcol2 = st.columns([1, 2])
                    with bcol1:
                        if st.button("Acak Sampel dari Filter", width="stretch"):
                            st.session_state.sim_sample_idx = int(np.random.choice(pool_indices))
                    with bcol2:
                        picked = st.selectbox(
                            f"Pilih Indeks Sampel ({len(pool_indices)} kandidat):",
                            options=pool_indices.tolist(),
                            index=pool_indices.tolist().index(st.session_state.sim_sample_idx),
                        )
                        st.session_state.sim_sample_idx = int(picked)

                    s_idx = st.session_state.sim_sample_idx
                    x_vec = X_ts[s_idx]
                    actual_act = ACTIVITY_NAMES[int(y_ts[s_idx])]
                    actual_macro = "DINAMIS" if int(y_ts[s_idx]) in DYNAMIC_CLASS_IDS else "STATIS"

                    st.info(f"**Ground Truth Sampel #{s_idx}:** `{actual_act}` (Kategori Makro: **{actual_macro}**)")

                    results = [
                        run_method_inference_single(m, x_vec, models_dict, selected_indices, fis_engine, force_fis=apply_fis_all)
                        for m in chosen_methods
                    ]

                    # Tabel Komparasi Antar Metode Terpilih
                    comp_rows = []
                    for r in results:
                        if "error" in r:
                            continue
                        is_ok = r["pred_label"] == actual_act
                        row = {
                            "Metode": r["short"],
                            "Fitur": f"{r['features_used']}",
                            "Prediksi": r["pred_label"],
                            "Status": "Benar" if is_ok else "Salah",
                            "Max Prob (%)": round(r["max_prob"], 2),
                            "Margin P1-P2 (%)": round(r["margin"], 2),
                            "Latensi (ms)": round(r["latency_ms"], 2),
                        }
                        if r["fis_detail"] is not None:
                            row["Act. Conf (%)"] = round(r["fis_detail"]["activity_confidence"], 2)
                            row["State Conf (%)"] = round(r["fis_detail"]["state_confidence"], 2)
                            row["Keputusan FIS"] = r["fis_detail"]["operational_decision"]
                        comp_rows.append(row)

                    st.markdown("#### Perbandingan Hasil Inferensi Antar Metode Terpilih")
                    st.dataframe(pd.DataFrame(comp_rows), width="stretch", hide_index=True)

                    # Visualisasi Perbandingan Probabilitas Softmax 6 Kelas
                    valid_res = [r for r in results if "error" not in r]
                    if valid_res:
                        fig_p, ax_p = plt.subplots(figsize=(10, 4.0))
                        x_pos = np.arange(len(ACTIVITY_NAMES))
                        n_m = len(valid_res)
                        bar_w = 0.78 / max(1, n_m)
                        palette = ["#6C757D", "#17A2B8", "#E67E22", "#1F4E79", "#1E8449"]
                        for idx_m, r in enumerate(valid_res):
                            offset = (idx_m - (n_m - 1) / 2.0) * bar_w
                            ax_p.bar(
                                x_pos + offset,
                                r["probs"] * 100.0,
                                width=bar_w,
                                label=r["short"],
                                color=palette[idx_m % len(palette)],
                            )
                        ax_p.set_xticks(x_pos)
                        ax_p.set_xticklabels(ACTIVITY_NAMES, rotation=15, ha="right")
                        ax_p.set_ylim(0, 108)
                        ax_p.set_ylabel("Probabilitas Softmax (%)")
                        ax_p.set_title(f"Distribusi Probabilitas 6 Kelas Antar Metode (Sampel #{s_idx} — Aktual: {actual_act})", fontweight="bold")
                        ax_p.grid(axis="y", linestyle="--", alpha=0.4)
                        ax_p.legend(loc="upper right", fontsize=8.5)
                        plt.tight_layout()
                        st.pyplot(fig_p)
                        plt.close(fig_p)

                        # Jejak Perhitungan Filter Data & FIS pada Sampel Ini
                        ref_r = valid_res[-1]
                        st.markdown("#### Jejak Perhitungan Filter Data & Keputusan Mamdani pada Sampel Ini")
                        jc1, jc2, jc3, jc4 = st.columns(4)
                        jc1.metric("Vektor Awal (561 Fitur)", f"Mean={np.mean(x_vec):.3f}", f"Std={np.std(x_vec):.3f}")
                        x_ga_vec = x_vec[selected_indices]
                        jc2.metric("Setelah Filter GA (250 Fitur)", f"Mean={np.mean(x_ga_vec):.3f}", f"Std={np.std(x_ga_vec):.3f}")
                        jc3.metric("Signal Energy", f"{ref_r['signal_energy']:.2f}%", f"tAccStd={ref_r['v_tBodyAccMag_std']:.2f}, fAccMean={ref_r['v_fBodyAccMag_mean']:.2f}")
                        jc4.metric("Kinematic Consistency", f"{ref_r['kinematic_consistency']:.2f}%", f"Fokus: {ref_r['short']}")

                        if ref_r["fis_detail"] is not None:
                            fd = ref_r["fis_detail"]
                            render_decision_banner(
                                fd["operational_decision"],
                                fd["decision_description"],
                                title_prefix=f"Keputusan Mamdani FIS ({ref_r['short']})",
                            )
                            if fd["fired_rules"]:
                                with st.expander(f"Lihat {fd['rule_fired_count']} Aturan Mamdani Terpicu ({ref_r['short']})"):
                                    st.dataframe(pd.DataFrame(fd["fired_rules"]), width="stretch", hide_index=True)

            # ---------------------------------------------------------------
            # SUB-TAB B: UPLOAD CSV BATCH MULTI-METODE
            # ---------------------------------------------------------------
            with tab_s2:
                st.markdown("Unggah file `.csv` berisi vektor fitur UCI HAR (**561 fitur penuh** untuk semua metode, atau **250 fitur GA** untuk Model B/D/E).")
                if sample_csv_path and os.path.exists(sample_csv_path):
                    with open(sample_csv_path, "rb") as f_csv:
                        st.download_button(
                            label="Download Contoh CSV Siap Uji (5 Sampel UCI HAR, 561 Fitur)",
                            data=f_csv.read(),
                            file_name="sample_har_test_5samples.csv",
                            mime="text/csv",
                        )

                uploaded = st.file_uploader("Upload file CSV fitur sensor:", type=["csv"])
                if uploaded is not None:
                    try:
                        df_up = pd.read_csv(uploaded)
                        X_up = df_up.select_dtypes(include=[np.number]).values
                        st.write(f"Dimensi data terbaca: **{X_up.shape[0]} baris × {X_up.shape[1]} kolom numerik**")

                        batch_summaries = []
                        combined_df = pd.DataFrame({"Sampel": np.arange(len(X_up))})
                        for m in chosen_methods:
                            try:
                                bout = run_method_inference_batch(m, X_up, models_dict, selected_indices, fis_engine, force_fis=apply_fis_all)
                                short_tag = bout["short"]
                                combined_df[f"{short_tag}_Pred"] = bout["pred_labels"]
                                combined_df[f"{short_tag}_Prob(%)"] = np.round(bout["max_prob"], 2)
                                if not np.isnan(bout["activity_confidence"]).all():
                                    combined_df[f"{short_tag}_ActConf(%)"] = np.round(bout["activity_confidence"], 2)
                                    combined_df[f"{short_tag}_Decision"] = bout["operational_decision"]

                                batch_summaries.append({
                                    "Metode": short_tag,
                                    "Status": "Sukses",
                                    "Sampel": len(X_up),
                                    "Mean Max Prob (%)": round(float(np.mean(bout["max_prob"])), 2),
                                    "Mean Margin (%)": round(float(np.mean(bout["margin"])), 2),
                                    "Total Waktu (ms)": round(bout["elapsed_ms"], 2),
                                })
                            except Exception as exc_m:
                                batch_summaries.append({
                                    "Metode": METHOD_SPECS[m]["short"],
                                    "Status": f"Dilewati: {exc_m}",
                                    "Sampel": len(X_up),
                                    "Mean Max Prob (%)": "-",
                                    "Mean Margin (%)": "-",
                                    "Total Waktu (ms)": "-",
                                })

                        st.dataframe(pd.DataFrame(batch_summaries), width="stretch", hide_index=True)
                        st.dataframe(combined_df, width="stretch", hide_index=True)
                        st.download_button(
                            "Download Hasil Batch Multi-Metode (.csv)",
                            data=combined_df.to_csv(index=False).encode("utf-8"),
                            file_name="final_multi_method_predictions.csv",
                            mime="text/csv",
                        )
                    except Exception as exc:
                        st.error(f"Gagal memproses CSV: {exc}")

            # ---------------------------------------------------------------
            # SUB-TAB C: SIMULASI GANGGUAN SINYAL (WHAT-IF NOISE & PERTURBATION)
            # ---------------------------------------------------------------
            with tab_s3:
                st.markdown("#### Uji Ketahanan (Robustness) Metode Terpilih terhadap Noise Sensor")
                if data_bundle is not None:
                    wc1, wc2, wc3 = st.columns(3)
                    w_idx = wc1.number_input("Indeks Sampel Uji:", 0, len(data_bundle["X_test"]) - 1, 1, 1)
                    noise_sigma = wc2.slider("Standar Deviasi Gaussian Noise (σ):", 0.0, 1.0, 0.20, 0.05)
                    scale_factor = wc3.slider("Faktor Pelemahan Sinyal (Gain):", 0.2, 1.5, 1.0, 0.1)

                    base_x = data_bundle["X_test"][int(w_idx)]
                    true_act_w = ACTIVITY_NAMES[int(data_bundle["y_test"][int(w_idx)])]
                    rng_w = np.random.default_rng(1234)
                    perturbed_x = np.clip(base_x * scale_factor + rng_w.normal(0.0, noise_sigma, size=base_x.shape), -1.0, 1.0)

                    st.caption(f"Ground Truth Sampel #{w_idx}: **{true_act_w}** | Parameter Gangguan: Gain = `{scale_factor:.1f}`, Noise σ = `{noise_sigma:.2f}`")

                    w_rows = []
                    for m in chosen_methods:
                        r_clean = run_method_inference_single(m, base_x, models_dict, selected_indices, fis_engine, force_fis=True)
                        r_noisy = run_method_inference_single(m, perturbed_x, models_dict, selected_indices, fis_engine, force_fis=True)
                        if "error" in r_clean or "error" in r_noisy:
                            continue
                        w_rows.append({
                            "Metode": r_clean["short"],
                            "Prediksi Bersih": r_clean["pred_label"],
                            "Prediksi Bernoise": r_noisy["pred_label"],
                            "Prob Bersih -> Bernoise": f"{r_clean['max_prob']:.1f}% -> {r_noisy['max_prob']:.1f}%",
                            "ActConf Bersih -> Bernoise": f"{r_clean['fis_detail']['activity_confidence']:.1f}% -> {r_noisy['fis_detail']['activity_confidence']:.1f}%",
                            "Keputusan FIS (Bernoise)": r_noisy["fis_detail"]["operational_decision"],
                        })
                    st.dataframe(pd.DataFrame(w_rows), width="stretch", hide_index=True)


# ===========================================================================
# MODUL 8: MODEL COMPARISON & FINAL UAS SUMMARY (W12-W16)
# ===========================================================================
elif menu == "8. Model Comparison & Final UAS":
    st.markdown('<div class="main-header">Model Comparison & Ringkasan Final UAS (Model A s.d. E)</div>', unsafe_allow_html=True)
    st.markdown('<div class="sub-header">Ablation Study Menyeluruh: Dampak GA, PSO, dan Mamdani Decision-Support Layer</div>', unsafe_allow_html=True)

    if comp_w14:
        mA, mB, mC, mD = comp_w14["model_a"], comp_w14["model_b"], comp_w14["model_c"], comp_w14["model_d"]
        df_ablation = pd.DataFrame([
            {"Model": "Model A (Baseline)", "Fitur": "561 (100%)", "GA": "Tidak", "PSO": "Default", "Test Accuracy": f"{mA['accuracy']*100:.2f}%", "Macro F1": f"{mA['f1_score']*100:.2f}%", "Peran Eksperimen": "Benchmark awal CNN-LSTM (W12)"},
            {"Model": "Model B (GA + NN)", "Fitur": "250 (-55.44%)", "GA": "Ya", "PSO": "Default", "Test Accuracy": f"{mB['accuracy']*100:.2f}%", "Macro F1": f"{mB['f1_score']*100:.2f}%", "Peran Eksperimen": "Mengukur dampak reduksi fitur GA (W13)"},
            {"Model": "Model C (PSO + NN)", "Fitur": "561 (100%)", "GA": "Tidak", "PSO": "Optimal", "Test Accuracy": f"{mC['accuracy']*100:.2f}%", "Macro F1": f"{mC['f1_score']*100:.2f}%", "Peran Eksperimen": "Mengukur dampak tuning hyperparameter PSO (W14)"},
            {"Model": "Model D (GA + PSO + NN)", "Fitur": "250 (-55.44%)", "GA": "Ya", "PSO": "Optimal", "Test Accuracy": f"{mD['accuracy']*100:.2f}%", "Macro F1": f"{mD['f1_score']*100:.2f}%", "Peran Eksperimen": "Prediktor inti paling ringan & efisien (W14)"},
            {"Model": "Model E (Model D + Mamdani FIS)", "Fitur": "250 (-55.44%)", "GA": "Ya", "PSO": "Optimal + FIS", "Test Accuracy": "96.67% (AUTO-EXECUTE)", "Macro F1": "Decision Support", "Peran Eksperimen": "Mitigasi risiko salah prediksi & confidence (W15–W16)"},
        ])
        st.dataframe(df_ablation, width="stretch", hide_index=True)

    col1, col2 = st.columns(2)
    with col1:
        p_four = find_plot("four_models_comparison_bar.png")
        if p_four:
            st.image(p_four, caption="Ablation Study: Akurasi dan Macro F1 Model A, B, C, dan D", width="stretch")
    with col2:
        p_prog = find_plot("hybrid_system_progression.png")
        if p_prog:
            st.image(p_prog, caption="Evolusi Keandalan Sistem Hibrida (Model A s.d. Model E Auto-Execute)", width="stretch")

    if fuzzy_eval:
        st.markdown("### Kalibrasi Keputusan Mamdani FIS pada Isolated Test Set (2,947 Sampel)")
        st.dataframe(pd.DataFrame(fuzzy_eval["decision_tier_breakdown"]), width="stretch", hide_index=True)
        p_sep = find_plot("fis_confidence_separation.png")
        if p_sep:
            st.image(p_sep, caption="Validasi Pemisahan Skor Fuzzy Confidence: Prediksi Benar vs Prediksi Salah", width="stretch")

        st.success(
            "Kesimpulan Ilmiah Final (W12–W16): Filter GA memangkas 55.44% fitur (561 -> 250) dengan trade-off akurasi mentah "
            "87.95% -> 83.34% (Model D, setelah dipulihkan PSO +1.09% dari Model B). Penambahan Mamdani FIS (Model E) memisahkan "
            "prediksi berkeyakinan tinggi secara akurat: 59.04% populasi masuk tier AUTO-EXECUTE dengan akurasi empiris 96.67%!"
        )
