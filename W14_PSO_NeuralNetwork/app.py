"""
=============================================================================
TUGAS BESAR KECERDASAN BUATAN (TE2514031) - SEMESTER GASAL 2026/2027
Kelompok 13: Human Activity Recognition from Smartphone Sensors
Dashboard Streamlit Terintegrasi FINAL (Tampilan Presentasi UAS)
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
    page_title="HAR Hybrid AI | Kelompok 13",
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

IDX_BODY_ACC_MAG_STD = 201   # tBodyAccMag-std()
IDX_FREQ_ACC_MAG_MEAN = 502  # fBodyAccMag-mean()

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
        "desc": "561 fitur penuh + hyperparameter standar.",
    },
    "Model B: GA + CNN-LSTM": {
        "short": "Model B (GA+NN)",
        "features": 250,
        "uses_ga": True,
        "uses_pso": False,
        "uses_fis": False,
        "default_cfg": {"cnn_filters": 64, "kernel_size": 5, "lstm_units": 64, "dropout_rate": 0.3, "learning_rate": 0.001},
        "desc": "250 fitur terpilih GA (-55.44%) + hyperparameter standar.",
    },
    "Model C: PSO + CNN-LSTM": {
        "short": "Model C (PSO+NN)",
        "features": 561,
        "uses_ga": False,
        "uses_pso": True,
        "uses_fis": False,
        "default_cfg": {"cnn_filters": 96, "kernel_size": 5, "lstm_units": 76, "dropout_rate": 0.45, "learning_rate": 0.00122},
        "desc": "561 fitur penuh + hyperparameter optimal hasil PSO.",
    },
    "Model D: GA + PSO + CNN-LSTM": {
        "short": "Model D (GA+PSO+NN)",
        "features": 250,
        "uses_ga": True,
        "uses_pso": True,
        "uses_fis": False,
        "default_cfg": {"cnn_filters": 96, "kernel_size": 5, "lstm_units": 76, "dropout_rate": 0.45, "learning_rate": 0.00122},
        "desc": "250 fitur terpilih GA + hyperparameter optimal hasil PSO.",
    },
    "Model E: Hybrid Lengkap (GA+PSO+CNN-LSTM+Mamdani FIS)": {
        "short": "Model E (Full Hybrid+FIS)",
        "features": 250,
        "uses_ga": True,
        "uses_pso": True,
        "uses_fis": True,
        "default_cfg": {"cnn_filters": 96, "kernel_size": 5, "lstm_units": 76, "dropout_rate": 0.45, "learning_rate": 0.00122},
        "desc": "Model D + Lapisan Keputusan Mamdani FIS (27 aturan).",
    },
}


def resolve_file(filename, search_dirs):
    for d in search_dirs:
        p = os.path.join(d, filename)
        if os.path.exists(p):
            return p
    return None


# ---------------------------------------------------------------------------
# 2. CSS Styling (Bersih & Ramah Proyektor Presentasi)
# ---------------------------------------------------------------------------
st.markdown(
    """
<style>
    .main-header {
        font-size: 26px;
        font-weight: 700;
        color: #0F2942;
        margin-bottom: 2px;
    }
    .sub-header {
        font-size: 14px;
        color: #4A5568;
        margin-bottom: 14px;
    }
    .hero-banner {
        background: linear-gradient(90deg, #0F2942 0%, #1E4E79 100%);
        color: #FFFFFF;
        padding: 16px 20px;
        border-radius: 10px;
        margin-bottom: 16px;
        font-size: 15px;
        line-height: 1.5;
    }
    .formula-card {
        background-color: #F8FAFC;
        border-left: 4px solid #1E4E79;
        padding: 12px 16px;
        border-radius: 6px;
        margin-bottom: 10px;
        font-size: 14px;
    }
    .decision-box-exec {
        background-color: #E8F8F0;
        border-left: 6px solid #1E8449;
        padding: 12px 16px;
        border-radius: 6px;
        margin: 8px 0;
    }
    .decision-box-mon {
        background-color: #EBF5FB;
        border-left: 6px solid #2980B9;
        padding: 12px 16px;
        border-radius: 6px;
        margin: 8px 0;
    }
    .decision-box-ver {
        background-color: #FEF5E7;
        border-left: 6px solid #E67E22;
        padding: 12px 16px;
        border-radius: 6px;
        margin: 8px 0;
    }
    .decision-box-hold {
        background-color: #FDEDEC;
        border-left: 6px solid #C0392B;
        padding: 12px 16px;
        border-radius: 6px;
        margin: 8px 0;
    }
</style>
""",
    unsafe_allow_html=True,
)


# ---------------------------------------------------------------------------
# 3. Arsitektur Neural Network & Mamdani FIS (Tidak Diubah Sama Sekali)
# ---------------------------------------------------------------------------
class ConfigurableCNNLSTM(nn.Module):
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
# 4. Cached Loaders & Inference Helpers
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
# 5. Memuat Artefak & Model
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
# 6. Sidebar Navigasi Ringkas
# ---------------------------------------------------------------------------
st.sidebar.markdown(
    """
<div style="background:#0F2942;color:#fff;padding:12px;border-radius:8px;text-align:center;margin-bottom:12px;">
    <div style="font-size:15px;font-weight:700;">KELOMPOK 13 • ITK</div>
    <div style="font-size:12px;opacity:0.9;">Hybrid AI HAR (TE2514031)</div>
</div>
""",
    unsafe_allow_html=True,
)

menu = st.sidebar.radio(
    "Navigasi Presentasi:",
    [
        "1. Overview Sistem",
        "2. Dataset & Preprocessing",
        "3. GA Feature Selection",
        "4. PSO Hyperparameter Tuning",
        "5. Neural Network (CNN-LSTM)",
        "6. Fuzzy Inference System",
        "7. Live Simulation (Demo)",
        "8. Model Comparison & Kesimpulan",
    ],
)

st.sidebar.markdown("---")
st.sidebar.caption(f"Model Siap: {len(models_dict)}/4 CNN-LSTM + Mamdani FIS")
st.sidebar.caption("Dataset: UCI HAR ID 240 (10,299 sampel)")


# ===========================================================================
# HALAMAN 1: OVERVIEW SISTEM
# ===========================================================================
if menu == "1. Overview Sistem":
    st.markdown('<div class="main-header">Human Activity Recognition from Smartphone Sensors</div>', unsafe_allow_html=True)
    st.markdown('<div class="sub-header">Sistem AI Hibrida: GA + PSO + 1D-CNN-LSTM + Mamdani Fuzzy Inference System</div>', unsafe_allow_html=True)

    st.markdown(
        """
<div class="hero-banner">
<b>Tujuan Proyek:</b> Mengklasifikasikan 6 aktivitas manusia dari sensor akselerometer & giroskop smartphone secara akurat, ringan, dan terukur tingkat kepercayaannya menggunakan kombinasi seleksi fitur evolusioner (<b>GA</b>), optimasi arsitektur (<b>PSO</b>), pembelajaran mendalam (<b>CNN-LSTM</b>), serta pendukung keputusan (<b>Mamdani FIS</b>).
</div>
""",
        unsafe_allow_html=True,
    )

    k1, k2, k3, k4 = st.columns(4)
    k1.metric("Total Dataset UCI HAR", "10,299 Sampel", "30 Subjek (0 Leakage)")
    k2.metric("Reduksi Fitur (GA)", "250 / 561 Fitur", "-55.44% Dimensi")
    k3.metric("Akurasi Model D (GA+PSO)", f"{comp_w14['model_d']['accuracy']*100:.2f}%" if comp_w14 else "83.34%", "Baseline: 87.95%")
    k4.metric("Reliabilitas Tier Auto-Execute", "96.67%", "59.04% Populasi Uji")

    col1, col2 = st.columns([1.5, 1.2])
    with col1:
        st.markdown("### Arsitektur Pipeline End-to-End")
        st.code(
            "1. Dataset UCI HAR (561 Fitur, 30 Subjek)\n"
            "      └─▶ Subject-Wise Split (16 Train | 5 Val | 9 Test)\n"
            "2. Genetic Algorithm (GA)\n"
            "      └─▶ Seleksi 561 -> 250 Fitur Kunci (-55.44%)\n"
            "3. Particle Swarm Optimization (PSO)\n"
            "      └─▶ Tuning CNN-LSTM (filters=96, kernel=5, lstm=76, drop=0.45)\n"
            "4. 1D-CNN-LSTM Prediction Engine\n"
            "      └─▶ Output 6 Probabilitas Kelas Aktivitas\n"
            "5. Mamdani Fuzzy Inference System (27 Rules)\n"
            "      └─▶ Activity & State Confidence -> Keputusan Operasional",
            language="text",
        )

    with col2:
        st.markdown("### Tim Pengembang — Kelompok 13")
        st.dataframe(
            pd.DataFrame([
                {"Anggota": "Muhammad Haekal", "Peran Utama": "Data Engineering & Preprocessing"},
                {"Anggota": "Ali Rizqi Nurpebrianto", "Peran Utama": "Genetic Algorithm (Feature Selection)"},
                {"Anggota": "Teodoro Junior Canoy", "Peran Utama": "PSO Tuning & CNN-LSTM Modeling"},
                {"Anggota": "Zuda Ersa Hidayat", "Peran Utama": "Mamdani FIS & Streamlit Deployment"},
            ]),
            use_container_width=True,
            hide_index=True,
        )
        st.info("**Mata Kuliah:** Kecerdasan Buatan (TE2514031) — Institut Teknologi Kalimantan\n\n**Dosen Pengampu:** Ir. Muhammad Ridho Dewanto, S.T., M.T.")


# ===========================================================================
# HALAMAN 2: DATASET & PREPROCESSING
# ===========================================================================
elif menu == "2. Dataset & Preprocessing":
    st.markdown('<div class="main-header">Dataset Explorer & Pencegahan Data Leakage</div>', unsafe_allow_html=True)
    st.markdown('<div class="sub-header">UCI Machine Learning Repository ID 240 • Partisi Berbasis Subjek (Subject-Wise Split)</div>', unsafe_allow_html=True)

    c1, c2, c3, c4 = st.columns(4)
    c1.metric("Training Set (16 Subjek)", "5,459 Sampel", "53.0%")
    c2.metric("Validation Set (5 Subjek)", "1,893 Sampel", "18.4%")
    c3.metric("Test Set Terisolasi (9 Subjek)", "2,947 Sampel", "28.6%")
    c4.metric("Missing Values & Overlap", "0 / 0", "Zero Data Leakage")

    col_a, col_b = st.columns(2)
    with col_a:
        p_dist = find_plot("eda_class_distribution.png")
        if p_dist:
            st.image(p_dist, caption="Distribusi 6 Kelas Aktivitas (Seimbang di Setiap Partisi)", use_container_width=True)
    with col_b:
        p_sig = find_plot("eda_sensor_signals.png")
        if p_sig:
            st.image(p_sig, caption="Karakteristik Sinyal: Aktivitas Dinamis (Walking) vs Statis (Sitting)", use_container_width=True)

    st.markdown("### Rincian Sampel per Kelas Aktivitas")
    df_cls = pd.DataFrame([
        {"ID": 1, "Aktivitas": "WALKING", "Tipe": "Dinamis", "Train": 925, "Validation": 301, "Test": 496, "Total": 1722},
        {"ID": 2, "Aktivitas": "WALKING_UPSTAIRS", "Tipe": "Dinamis", "Train": 798, "Validation": 275, "Test": 471, "Total": 1544},
        {"ID": 3, "Aktivitas": "WALKING_DOWNSTAIRS", "Tipe": "Dinamis", "Train": 727, "Validation": 259, "Test": 420, "Total": 1406},
        {"ID": 4, "Aktivitas": "SITTING", "Tipe": "Statis", "Train": 958, "Validation": 328, "Test": 491, "Total": 1777},
        {"ID": 5, "Aktivitas": "STANDING", "Tipe": "Statis", "Train": 1009, "Validation": 365, "Test": 532, "Total": 1906},
        {"ID": 6, "Aktivitas": "LAYING", "Tipe": "Statis", "Train": 1042, "Validation": 365, "Test": 537, "Total": 1944},
    ])
    st.dataframe(df_cls, use_container_width=True, hide_index=True)

    with st.expander("Detail Teknis: Pemfilteran Sinyal 50 Hz & Pembuktian Zero-Leakage"):
        st.markdown(
            """
* **Pemisahan Subjek Ketat:** Subjek latih (16 subjek), validasi (subjek `21, 27, 28, 29, 30`), dan uji (9 subjek) terpisah sepenuhnya sehingga model diuji pada individu yang belum pernah dilihat.
* **Pemrosesan Sinyal Sensor (50 Hz):** Noise frekuensi tinggi dibersihkan dengan *Butterworth Low-Pass* ($f_c = 20\\text{ Hz}$), komponen gravitasi dipisahkan pada $f_c = 0.3\\text{ Hz}$, dibagi ke jendela 128 sampel (2,56 detik, *overlap* 50%), lalu dinormalisasi ke rentang $[-1, 1]$.
"""
        )
        if data_bundle is not None:
            dropped_indices = [i for i in range(561) if i not in set(selected_indices)]
            X_sub = data_bundle["X_test"]
            st.dataframe(
                pd.DataFrame([
                    {"Ruang Fitur": "Sebelum Filter GA (Penuh)", "Dimensi": 561, "Mean Varians": round(float(np.mean(np.var(X_sub, axis=0))), 5)},
                    {"Ruang Fitur": "Lolos Filter GA (Terpilih)", "Dimensi": len(selected_indices), "Mean Varians": round(float(np.mean(np.var(X_sub[:, selected_indices], axis=0))), 5)},
                    {"Ruang Fitur": "Dieliminasi GA (Redundan)", "Dimensi": len(dropped_indices), "Mean Varians": round(float(np.mean(np.var(X_sub[:, dropped_indices], axis=0))), 5)},
                ]),
                use_container_width=True,
                hide_index=True,
            )


# ===========================================================================
# HALAMAN 3: GA FEATURE SELECTION
# ===========================================================================
elif menu == "3. GA Feature Selection":
    st.markdown('<div class="main-header">Genetic Algorithm (GA) — Seleksi Fitur</div>', unsafe_allow_html=True)
    st.markdown('<div class="sub-header">Reduksi Kromosom Biner 561-Bit Menjadi 250 Fitur Paling Informatif</div>', unsafe_allow_html=True)

    c1, c2, c3, c4 = st.columns(4)
    c1.metric("Dimensi Awal", "561 Fitur")
    c2.metric("Fitur Terpilih (Seed 123)", f"{len(selected_indices)} Fitur", "-55.44% Reduksi")
    c3.metric("Best Fitness Score", "0.9125", "α = 0.85")
    c4.metric("Surrogate Val Accuracy", "97.68%", "Ridge Evaluator")

    col1, col2 = st.columns(2)
    with col1:
        p_gaconv = find_plot("ga_convergence_multiseed.png")
        if p_gaconv:
            st.image(p_gaconv, caption="Kurva Konvergensi Multi-Seed GA (Seed 42, 123, 999)", use_container_width=True)
    with col2:
        p_gared = find_plot("ga_feature_reduction_bar.png")
        if p_gared:
            st.image(p_gared, caption="Perbandingan Jumlah Fitur Sebelum vs Sesudah GA", use_container_width=True)

    if ga_data:
        st.markdown("### Rekapitulasi Eksperimen Multi-Seed GA (3 Independent Runs)")
        rows_ga = []
        for run in ga_data:
            rows_ga.append({
                "Seed": run["seed"],
                "Best Fitness": round(run["best_fitness"], 4),
                "Surrogate Val Acc": f"{run['best_val_acc']*100:.2f}%",
                "Fitur Terpilih": run["num_selected"],
                "Reduksi Dimensi": f"{run['reduction_pct']:.2f}%",
                "Waktu Komputasi (dtk)": round(run["elapsed_seconds"], 2),
            })
        st.dataframe(pd.DataFrame(rows_ga), use_container_width=True, hide_index=True)

    with st.expander("Detail Fungsi Fitness & Daftar 561 Fitur (Terpilih vs Dieliminasi)"):
        st.latex(r"\text{Fitness}(c) = 0.85 \cdot \text{Akurasi}_{\text{val}}(c) + 0.15 \cdot \left(1 - \frac{\sum_{j=1}^{561} c_j}{561}\right)")
        if df_ga_feats is not None:
            q_stat = st.radio("Filter Status Fitur:", ["Semua (561)", "Hanya Terpilih (250)", "Hanya Dieliminasi (311)"], horizontal=True)
            view_df = df_ga_feats.copy()
            if q_stat.startswith("Hanya Terpilih"):
                view_df = view_df[view_df["Selected_by_GA"]]
            elif q_stat.startswith("Hanya Dieliminasi"):
                view_df = view_df[~view_df["Selected_by_GA"]]
            st.dataframe(view_df, use_container_width=True, height=300, hide_index=True)


# ===========================================================================
# HALAMAN 4: PSO HYPERPARAMETER TUNING
# ===========================================================================
elif menu == "4. PSO Hyperparameter Tuning":
    st.markdown('<div class="main-header">Particle Swarm Optimization (PSO) — Tuning Hyperparameter</div>', unsafe_allow_html=True)
    st.markdown('<div class="sub-header">Pencarian Konfigurasi Optimal 1D-CNN-LSTM pada Ruang 5 Dimensi</div>', unsafe_allow_html=True)

    if pso_data:
        cfg = pso_data["gbest_config"]
        c1, c2, c3, c4, c5 = st.columns(5)
        c1.metric("CNN Filters", f"{cfg['cnn_filters']}", "Default: 64")
        c2.metric("Kernel Size", f"{cfg['kernel_size']}", "Default: 5")
        c3.metric("LSTM Units", f"{cfg['lstm_units']}", "Default: 64")
        c4.metric("Dropout Rate", f"{cfg['dropout_rate']}", "Default: 0.30")
        c5.metric("Learning Rate", f"{cfg['learning_rate']}", "Default: 0.001")
        st.success(f"Global Best Validation Macro F1: **{pso_data['gbest_val_f1']*100:.2f}%** (Durasi Pencarian: {pso_data['elapsed_seconds']:.1f} detik)")

    col1, col2 = st.columns(2)
    with col1:
        p_psoconv = find_plot("pso_convergence_gbest.png")
        if p_psoconv:
            st.image(p_psoconv, caption="Kurva Konvergensi gbest PSO (5 Iterasi × 6 Partikel)", use_container_width=True)
    with col2:
        p_psotraj = find_plot("pso_particle_trajectories.png")
        if p_psotraj:
            st.image(p_psotraj, caption="Trajektori Eksplorasi Partikel pada Ruang Pencarian", use_container_width=True)

    st.markdown("### Perbandingan Ruang Pencarian & Konfigurasi Terbaik")
    st.dataframe(
        pd.DataFrame([
            {"Hyperparameter": "cnn_filters", "Ruang Pencarian": "[32, 112] (int)", "Default (Model A/B)": "64", "Optimal PSO (Model C/D)": "96"},
            {"Hyperparameter": "kernel_size", "Ruang Pencarian": "{3, 5, 7} (ganjil)", "Default (Model A/B)": "5", "Optimal PSO (Model C/D)": "5"},
            {"Hyperparameter": "lstm_units", "Ruang Pencarian": "[32, 112] (int)", "Default (Model A/B)": "64", "Optimal PSO (Model C/D)": "76"},
            {"Hyperparameter": "dropout_rate", "Ruang Pencarian": "[0.10, 0.45]", "Default (Model A/B)": "0.30", "Optimal PSO (Model C/D)": "0.45"},
            {"Hyperparameter": "learning_rate", "Ruang Pencarian": "[0.0005, 0.0040]", "Default (Model A/B)": "0.00100", "Optimal PSO (Model C/D)": "0.00122"},
        ]),
        use_container_width=True,
        hide_index=True,
    )

    if pso_data and "history" in pso_data:
        with st.expander("Detail Rumus Update Kecepatan & Log Posisi Partikel per Iterasi"):
            st.latex(r"v_i^{(t+1)} = w v_i^{(t)} + c_1 r_1 (p_{\text{best}, i} - x_i^{(t)}) + c_2 r_2 (g_{\text{best}} - x_i^{(t)})")
            it_sel = st.selectbox("Pilih Iterasi:", pso_data["history"]["iteration"])
            it_rows = [
                {
                    "Partikel": p["particle_id"],
                    **p["config"],
                    "Val F1 (%)": round(p["val_f1"] * 100, 2),
                    "Val Acc (%)": round(p["val_acc"] * 100, 2),
                }
                for p in pso_data["history"]["particle_positions"][it_sel - 1]
            ]
            st.dataframe(pd.DataFrame(it_rows), use_container_width=True, hide_index=True)


# ===========================================================================
# HALAMAN 5: NEURAL NETWORK (1D-CNN-LSTM)
# ===========================================================================
elif menu == "5. Neural Network (CNN-LSTM)":
    st.markdown('<div class="main-header">Neural Network: Evaluasi 1D-CNN-LSTM (Model A–D)</div>', unsafe_allow_html=True)
    st.markdown('<div class="sub-header">Performa Klasifikasi pada Isolated Test Set (2,947 Sampel dari 9 Subjek Uji)</div>', unsafe_allow_html=True)

    if comp_w14:
        c1, c2, c3, c4 = st.columns(4)
        c1.metric("Model A (Baseline, 561)", f"{comp_w14['model_a']['accuracy']*100:.2f}%", f"Macro F1: {comp_w14['model_a']['f1_score']*100:.2f}%")
        c2.metric("Model B (GA+NN, 250)", f"{comp_w14['model_b']['accuracy']*100:.2f}%", f"Macro F1: {comp_w14['model_b']['f1_score']*100:.2f}%")
        c3.metric("Model C (PSO+NN, 561)", f"{comp_w14['model_c']['accuracy']*100:.2f}%", f"Macro F1: {comp_w14['model_c']['f1_score']*100:.2f}%")
        c4.metric("Model D (GA+PSO+NN, 250)", f"{comp_w14['model_d']['accuracy']*100:.2f}%", f"Macro F1: {comp_w14['model_d']['f1_score']*100:.2f}%")

    col1, col2 = st.columns(2)
    with col1:
        p_dcurve = find_plot("model_d_training_curves.png")
        if p_dcurve:
            st.image(p_dcurve, caption="Kurva Training & Validation Model D (GA + PSO + CNN-LSTM)", use_container_width=True)
    with col2:
        p_dcm = find_plot("model_d_confusion_matrix.png")
        if p_dcm:
            st.image(p_dcm, caption="Confusion Matrix Model D pada Test Set (2,947 Sampel)", use_container_width=True)

    with st.expander("Arsitektur Jaringan & Confusion Matrix Pembanding (Model A, B, C)"):
        st.code(
            "Input (Batch, F)  [F=561 untuk Model A/C | F=250 untuk Model B/D]\n"
            "  └─▶ Conv1D(1 -> cnn_filters, kernel=5) -> BatchNorm1d -> ReLU -> MaxPool1d(2)\n"
            "  └─▶ LSTM(cnn_filters -> lstm_units) -> Dropout(dropout_rate) -> Linear(6 Kelas)",
            language="text",
        )
        ca, cb, cc = st.columns(3)
        if find_plot("baseline_confusion_matrix.png"):
            ca.image(find_plot("baseline_confusion_matrix.png"), caption="Model A (Baseline)", use_container_width=True)
        if find_plot("model_b_confusion_matrix.png"):
            cb.image(find_plot("model_b_confusion_matrix.png"), caption="Model B (GA+NN)", use_container_width=True)
        if find_plot("model_c_confusion_matrix.png"):
            cc.image(find_plot("model_c_confusion_matrix.png"), caption="Model C (PSO+NN)", use_container_width=True)


# ===========================================================================
# HALAMAN 6: FUZZY INFERENCE SYSTEM (MAMDANI)
# ===========================================================================
elif menu == "6. Fuzzy Inference System":
    st.markdown('<div class="main-header">Mamdani Fuzzy Inference System (Decision-Support Layer)</div>', unsafe_allow_html=True)
    st.markdown('<div class="sub-header">Mengubah Probabilitas NN & Konsistensi Energi Sensor Menjadi Keputusan Operasional</div>', unsafe_allow_html=True)

    if fuzzy_eval:
        qa = fuzzy_eval["quality_assurance"]
        sep = fuzzy_eval["confidence_separation"]
        c1, c2, c3, c4 = st.columns(4)
        c1.metric("Basis Aturan Mamdani", f"{qa['total_rules']} Rules", "3 Input × 2 Output")
        c2.metric("Cakupan Ruang Grid", f"{qa['coverage_pct']:.1f}%", "0 Dead Zones")
        c3.metric("Confidence Prediksi Benar", f"{sep['correct_mean_act_conf']:.2f}%")
        c4.metric("Confidence Prediksi Salah", f"{sep['incorrect_mean_act_conf']:.2f}%", f"Selisih +{sep['correct_mean_act_conf']-sep['incorrect_mean_act_conf']:.1f}%")

    tab_sim, tab_mf, tab_rules = st.tabs([
        "1. Simulator Interaktif Mamdani",
        "2. Fungsi Keanggotaan & Control Surface",
        "3. Tabel 27 Aturan & Validasi QA",
    ])

    with tab_sim:
        sc1, sc2, sc3 = st.columns(3)
        in_pmax = sc1.slider("Max Probability Model (%)", 0.0, 100.0, 85.0, 1.0)
        in_margin = sc2.slider("Probability Margin P1−P2 (%)", 0.0, 100.0, 68.0, 1.0)
        in_kin = sc3.slider("Kinematic Consistency (%)", 0.0, 100.0, 90.0, 1.0)

        sim_res = fis_engine.infer(in_pmax, in_margin, in_kin, return_details=True)
        m1, m2, m3 = st.columns(3)
        m1.metric("Activity Confidence", f"{sim_res['activity_confidence']:.2f}%")
        m2.metric("State Confidence", f"{sim_res['state_confidence']:.2f}%")
        m3.metric("Aturan Aktif", f"{sim_res['rule_fired_count']} dari 27 Aturan")
        render_decision_banner(sim_res["operational_decision"], sim_res["decision_description"])

        fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(11, 3.2))
        u = fis_engine.u
        ax1.fill_between(u, 0, sim_res["agg_act_curve"], color="#1E8449", alpha=0.45)
        ax1.plot(u, sim_res["agg_act_curve"], color="#145A32", linewidth=2)
        ax1.axvline(sim_res["activity_confidence"], color="#C0392B", linestyle="--", linewidth=2, label=f"Centroid = {sim_res['activity_confidence']:.1f}%")
        ax1.set_title("Defuzzifikasi Activity Confidence", fontweight="bold")
        ax1.set_ylim(0, 1.05)
        ax1.grid(True, linestyle="--", alpha=0.4)
        ax1.legend()

        ax2.fill_between(u, 0, sim_res["agg_state_curve"], color="#2980B9", alpha=0.45)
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
            with st.expander("Lihat Detail Aturan Mamdani yang Terpicu"):
                st.dataframe(pd.DataFrame(sim_res["fired_rules"]), use_container_width=True, hide_index=True)

    with tab_mf:
        col_m1, col_m2 = st.columns(2)
        p_mf = find_plot("fis_membership_functions.png")
        p_sf = find_plot("fis_control_surface.png")
        if p_mf:
            col_m1.image(p_mf, caption="Membership Functions (3 Input & 2 Output)", use_container_width=True)
        if p_sf:
            col_m2.image(p_sf, caption="Control Surface Mamdani FIS", use_container_width=True)

    with tab_rules:
        rules_df_show = df_rules if df_rules is not None else pd.DataFrame(fis_engine.rules)
        st.dataframe(rules_df_show, use_container_width=True, hide_index=True, height=340)
        if fuzzy_eval:
            st.markdown("#### Pengujian Skenario Ekstrem (Quality Assurance)")
            st.dataframe(pd.DataFrame(fuzzy_eval["quality_assurance"]["extreme_scenarios"]), use_container_width=True, hide_index=True)


# ===========================================================================
# HALAMAN 7: LIVE SIMULATION (DEMO UTAMA UAS)
# ===========================================================================
elif menu == "7. Live Simulation (Demo)":
    st.markdown('<div class="main-header">Live Prediction & Decision Simulation</div>', unsafe_allow_html=True)
    st.markdown('<div class="sub-header">Demonstrasi Inferensi Real-Time Antar Model (A s.d. E) & Keputusan Mamdani FIS</div>', unsafe_allow_html=True)

    all_method_names = list(METHOD_SPECS.keys())
    avail_methods = [
        m for m in all_method_names
        if (("Model D: GA + PSO + CNN-LSTM" if m.startswith("Model E") else m) in models_dict)
    ]

    if not avail_methods:
        st.error("Checkpoint model (.pt) tidak ditemukan.")
    else:
        default_demo = [m for m in avail_methods if any(x in m for x in ["Model A", "Model D", "Model E"])]
        if "sim_selected_methods" not in st.session_state:
            st.session_state.sim_selected_methods = default_demo if default_demo else avail_methods

        p1, p2, p3 = st.columns(3)
        if p1.button("Preset Demo Inti (A, D, E)", use_container_width=True):
            st.session_state.sim_selected_methods = default_demo if default_demo else avail_methods
        if p2.button("Tampilkan Semua Model (A–E)", use_container_width=True):
            st.session_state.sim_selected_methods = avail_methods
        if p3.button("Fokus Hybrid Akhir (Model E)", use_container_width=True):
            st.session_state.sim_selected_methods = [m for m in avail_methods if "Model E" in m]

        chosen_methods = st.multiselect(
            "Metode yang Dijalankan:",
            options=avail_methods,
            key="sim_selected_methods",
        )
        apply_fis_all = st.checkbox("Aktifkan evaluasi Mamdani FIS pada seluruh model pembanding", value=True)

        if not chosen_methods:
            st.warning("Pilih minimal satu metode di atas.")
        else:
            tab_s1, tab_s2, tab_s3 = st.tabs([
                "A. Uji Sampel Nyata (Test Set)",
                "B. Upload File CSV (Batch)",
                "C. Uji Ketahanan Noise (What-If)",
            ])

            with tab_s1:
                if data_bundle is None:
                    st.warning("Dataset uji tidak ditemukan.")
                else:
                    X_ts = data_bundle["X_test"]
                    y_ts = data_bundle["y_test"]

                    c_sel1, c_sel2, c_sel3 = st.columns([1.4, 1.4, 1.0])
                    f_act = c_sel1.selectbox("Filter Aktivitas Aktual:", ["Semua Aktivitas"] + ACTIVITY_NAMES)
                    pool_indices = np.arange(len(X_ts)) if f_act == "Semua Aktivitas" else np.where(y_ts == ACTIVITY_NAMES.index(f_act))[0]

                    if "sim_sample_idx" not in st.session_state or st.session_state.sim_sample_idx not in pool_indices:
                        st.session_state.sim_sample_idx = int(pool_indices[0])

                    picked = c_sel2.selectbox(
                        f"Indeks Sampel Uji ({len(pool_indices)} data):",
                        options=pool_indices.tolist(),
                        index=pool_indices.tolist().index(st.session_state.sim_sample_idx),
                    )
                    st.session_state.sim_sample_idx = int(picked)

                    with c_sel3:
                        st.write("")
                        if st.button("Acak Sampel Uji", use_container_width=True):
                            st.session_state.sim_sample_idx = int(np.random.choice(pool_indices))
                            st.rerun()

                    s_idx = st.session_state.sim_sample_idx
                    x_vec = X_ts[s_idx]
                    actual_act = ACTIVITY_NAMES[int(y_ts[s_idx])]
                    actual_macro = "DINAMIS" if int(y_ts[s_idx]) in DYNAMIC_CLASS_IDS else "STATIS"

                    st.info(f"**Ground Truth Sampel #{s_idx}:** `{actual_act}` (Kategori Gerak: **{actual_macro}**)")

                    results = [
                        run_method_inference_single(m, x_vec, models_dict, selected_indices, fis_engine, force_fis=apply_fis_all)
                        for m in chosen_methods
                    ]
                    valid_res = [r for r in results if "error" not in r]

                    comp_rows = []
                    for r in valid_res:
                        row = {
                            "Metode": r["short"],
                            "Fitur": r["features_used"],
                            "Prediksi": r["pred_label"],
                            "Hasil": "Benar" if r["pred_label"] == actual_act else "Salah",
                            "Max Prob (%)": round(r["max_prob"], 2),
                            "Margin (%)": round(r["margin"], 2),
                        }
                        if r["fis_detail"] is not None:
                            row["Act. Conf (%)"] = round(r["fis_detail"]["activity_confidence"], 2)
                            row["State Conf (%)"] = round(r["fis_detail"]["state_confidence"], 2)
                            row["Keputusan FIS"] = r["fis_detail"]["operational_decision"]
                        comp_rows.append(row)

                    st.dataframe(pd.DataFrame(comp_rows), use_container_width=True, hide_index=True)

                    if valid_res:
                        ref_r = valid_res[-1]
                        if ref_r["fis_detail"] is not None:
                            fd = ref_r["fis_detail"]
                            render_decision_banner(
                                fd["operational_decision"],
                                fd["decision_description"],
                                title_prefix=f"Keputusan Akhir ({ref_r['short']})",
                            )

                        col_v1, col_v2 = st.columns([1.6, 1.0])
                        with col_v1:
                            fig_p, ax_p = plt.subplots(figsize=(8.5, 3.6))
                            x_pos = np.arange(len(ACTIVITY_NAMES))
                            n_m = len(valid_res)
                            bar_w = 0.78 / max(1, n_m)
                            palette = ["#6C757D", "#17A2B8", "#E67E22", "#1E4E79", "#1E8449"]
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
                            ax_p.set_xticklabels(ACTIVITY_NAMES, rotation=15, ha="right", fontsize=8.5)
                            ax_p.set_ylim(0, 108)
                            ax_p.set_ylabel("Probabilitas (%)")
                            ax_p.set_title("Distribusi Probabilitas 6 Kelas", fontweight="bold")
                            ax_p.grid(axis="y", linestyle="--", alpha=0.4)
                            ax_p.legend(loc="upper right", fontsize=8)
                            plt.tight_layout()
                            st.pyplot(fig_p)
                            plt.close(fig_p)

                        with col_v2:
                            st.markdown("**Parameter Kinematik Sampel:**")
                            st.metric("Signal Energy", f"{ref_r['signal_energy']:.2f}%")
                            st.metric("Kinematic Consistency", f"{ref_r['kinematic_consistency']:.2f}%")
                            st.metric("Waktu Inferensi", f"{ref_r['latency_ms']:.2f} ms")

                        if ref_r["fis_detail"] is not None and ref_r["fis_detail"]["fired_rules"]:
                            with st.expander(f"Detail {ref_r['fis_detail']['rule_fired_count']} Aturan Mamdani Terpicu"):
                                st.dataframe(pd.DataFrame(ref_r["fis_detail"]["fired_rules"]), use_container_width=True, hide_index=True)

            with tab_s2:
                if sample_csv_path and os.path.exists(sample_csv_path):
                    with open(sample_csv_path, "rb") as f_csv:
                        st.download_button(
                            label="Download Contoh CSV Uji (5 Sampel, 561 Fitur)",
                            data=f_csv.read(),
                            file_name="sample_har_test_5samples.csv",
                            mime="text/csv",
                        )

                uploaded = st.file_uploader("Upload file CSV fitur sensor (561 atau 250 kolom):", type=["csv"])
                if uploaded is not None:
                    try:
                        df_up = pd.read_csv(uploaded)
                        X_up = df_up.select_dtypes(include=[np.number]).values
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
                                    "Mean Max Prob (%)": round(float(np.mean(bout["max_prob"])), 2),
                                    "Total Waktu (ms)": round(bout["elapsed_ms"], 2),
                                })
                            except Exception as exc_m:
                                batch_summaries.append({
                                    "Metode": METHOD_SPECS[m]["short"],
                                    "Status": f"Dilewati: {exc_m}",
                                    "Mean Max Prob (%)": "-",
                                    "Total Waktu (ms)": "-",
                                })

                        st.dataframe(pd.DataFrame(batch_summaries), use_container_width=True, hide_index=True)
                        st.dataframe(combined_df, use_container_width=True, hide_index=True)
                    except Exception as exc:
                        st.error(f"Gagal memproses CSV: {exc}")

            with tab_s3:
                if data_bundle is not None:
                    wc1, wc2, wc3 = st.columns(3)
                    w_idx = wc1.number_input("Indeks Sampel Uji:", 0, len(data_bundle["X_test"]) - 1, 1, 1)
                    noise_sigma = wc2.slider("Tingkat Noise Sensor (σ):", 0.0, 1.0, 0.25, 0.05)
                    scale_factor = wc3.slider("Faktor Gain Sinyal:", 0.2, 1.5, 1.0, 0.1)

                    base_x = data_bundle["X_test"][int(w_idx)]
                    true_act_w = ACTIVITY_NAMES[int(data_bundle["y_test"][int(w_idx)])]
                    rng_w = np.random.default_rng(1234)
                    perturbed_x = np.clip(base_x * scale_factor + rng_w.normal(0.0, noise_sigma, size=base_x.shape), -1.0, 1.0)

                    st.caption(f"Ground Truth Sampel #{w_idx}: **{true_act_w}** | Gain = `{scale_factor:.1f}`, Noise σ = `{noise_sigma:.2f}`")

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
                            "Prob (Bersih → Bernoise)": f"{r_clean['max_prob']:.1f}% → {r_noisy['max_prob']:.1f}%",
                            "ActConf (Bersih → Bernoise)": f"{r_clean['fis_detail']['activity_confidence']:.1f}% → {r_noisy['fis_detail']['activity_confidence']:.1f}%",
                            "Keputusan FIS Saat Bernoise": r_noisy["fis_detail"]["operational_decision"],
                        })
                    st.dataframe(pd.DataFrame(w_rows), use_container_width=True, hide_index=True)


# ===========================================================================
# HALAMAN 8: MODEL COMPARISON & KESIMPULAN FINAL
# ===========================================================================
elif menu == "8. Model Comparison & Kesimpulan":
    st.markdown('<div class="main-header">Model Comparison & Kesimpulan Final UAS</div>', unsafe_allow_html=True)
    st.markdown('<div class="sub-header">Ablation Study: Dampak GA, PSO, dan Mamdani Fuzzy Decision Layer</div>', unsafe_allow_html=True)

    if comp_w14:
        mA, mB, mC, mD = comp_w14["model_a"], comp_w14["model_b"], comp_w14["model_c"], comp_w14["model_d"]
        df_ablation = pd.DataFrame([
            {"Model": "Model A (Baseline)", "Fitur": "561 (100%)", "GA": "Tidak", "PSO": "Default", "Test Accuracy": f"{mA['accuracy']*100:.2f}%", "Macro F1": f"{mA['f1_score']*100:.2f}%", "Kontribusi Utama": "Benchmark awal 1D-CNN-LSTM"},
            {"Model": "Model B (GA + NN)", "Fitur": "250 (-55.44%)", "GA": "Ya", "PSO": "Default", "Test Accuracy": f"{mB['accuracy']*100:.2f}%", "Macro F1": f"{mB['f1_score']*100:.2f}%", "Kontribusi Utama": "Efisiensi dimensi fitur -55.44%"},
            {"Model": "Model C (PSO + NN)", "Fitur": "561 (100%)", "GA": "Tidak", "PSO": "Optimal", "Test Accuracy": f"{mC['accuracy']*100:.2f}%", "Macro F1": f"{mC['f1_score']*100:.2f}%", "Kontribusi Utama": "Optimasi hyperparameter arsitektur"},
            {"Model": "Model D (GA + PSO + NN)", "Fitur": "250 (-55.44%)", "GA": "Ya", "PSO": "Optimal", "Test Accuracy": f"{mD['accuracy']*100:.2f}%", "Macro F1": f"{mD['f1_score']*100:.2f}%", "Kontribusi Utama": "Prediktor inti ringan & teroptimasi"},
            {"Model": "Model E (Model D + Mamdani FIS)", "Fitur": "250 (-55.44%)", "GA": "Ya", "PSO": "Optimal + FIS", "Test Accuracy": "96.67% (Auto-Execute)", "Macro F1": "Decision Support", "Kontribusi Utama": "Penyaringan risiko salah prediksi"},
        ])
        st.dataframe(df_ablation, use_container_width=True, hide_index=True)

    col1, col2 = st.columns(2)
    with col1:
        p_four = find_plot("four_models_comparison_bar.png")
        if p_four:
            st.image(p_four, caption="Perbandingan Akurasi & Macro F1 (Model A, B, C, D)", use_container_width=True)
    with col2:
        p_prog = find_plot("hybrid_system_progression.png")
        if p_prog:
            st.image(p_prog, caption="Peningkatan Keandalan Sistem Hibrida (Model A s.d. Model E)", use_container_width=True)

    if fuzzy_eval:
        st.markdown("### Distribusi Keputusan Mamdani FIS pada Isolated Test Set (2,947 Sampel)")
        col_f1, col_f2 = st.columns([1.3, 1.0])
        with col_f1:
            st.dataframe(pd.DataFrame(fuzzy_eval["decision_tier_breakdown"]), use_container_width=True, hide_index=True)
        with col_f2:
            p_sep = find_plot("fis_confidence_separation.png")
            if p_sep:
                st.image(p_sep, caption="Pemisahan Confidence: Benar vs Salah", use_container_width=True)

    st.success(
        "**Kesimpulan Utama:** Seleksi fitur GA memangkas **55.44%** dimensi sensor (561 → 250 fitur) dengan *trade-off* akurasi mentah "
        "87.95% → 83.34% (Model D, setelah dipulihkan PSO +1.09% dari Model B). Penambahan **Mamdani FIS (Model E)** berhasil memisahkan "
        "prediksi berkeyakinan tinggi secara akurat: **59.04%** data masuk tier `AUTO-EXECUTE` dengan akurasi empiris **96.67%**, "
        "sementara prediksi meragukan otomatis diarahkan ke `VERIFY` atau `HOLD`."
    )
