"""
=============================================================================
TUGAS BESAR KECERDASAN BUATAN (TE2514031) - SEMESTER GASAL 2026/2027
Kelompok 13: Human Activity Recognition from Smartphone Sensors
Dashboard Streamlit FINAL (Presentasi UAS W12–W16)

Desain Ringkas & Siap Presentasi:
  1. Menampilkan data penting saja tanpa mengubah hasil eksperimen yang sudah ada.
  2. Alur 5 Halaman mudah dipahami dosen:
     - Ringkasan Sistem
     - Data & Perhitungan Filter (Sinyal 50 Hz, Subject-Wise Split, Filter GA)
     - Metode Optimasi (GA, PSO, Mamdani FIS)
     - Model Pembanding (Ablation Study Model A–E)
     - Simulasi & Perbandingan Live (Opsi Uji Satu Metode atau Bandingkan Metode)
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
# 1. Konfigurasi Halaman & Path Artefak
# ---------------------------------------------------------------------------
st.set_page_config(
    page_title="HAR Hybrid AI FINAL | Kelompok 13",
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
        "desc": "561 fitur penuh + hyperparameter default.",
    },
    "Model B: GA + CNN-LSTM": {
        "short": "Model B (GA+NN)",
        "features": 250,
        "uses_ga": True,
        "uses_pso": False,
        "uses_fis": False,
        "default_cfg": {"cnn_filters": 64, "kernel_size": 5, "lstm_units": 64, "dropout_rate": 0.3, "learning_rate": 0.001},
        "desc": "250 fitur GA (-55.44%) + hyperparameter default.",
    },
    "Model C: PSO + CNN-LSTM": {
        "short": "Model C (PSO+NN)",
        "features": 561,
        "uses_ga": False,
        "uses_pso": True,
        "uses_fis": False,
        "default_cfg": {"cnn_filters": 96, "kernel_size": 5, "lstm_units": 76, "dropout_rate": 0.45, "learning_rate": 0.00122},
        "desc": "561 fitur penuh + hyperparameter optimal PSO.",
    },
    "Model D: GA + PSO + CNN-LSTM": {
        "short": "Model D (GA+PSO+NN)",
        "features": 250,
        "uses_ga": True,
        "uses_pso": True,
        "uses_fis": False,
        "default_cfg": {"cnn_filters": 96, "kernel_size": 5, "lstm_units": 76, "dropout_rate": 0.45, "learning_rate": 0.00122},
        "desc": "250 fitur GA + hyperparameter optimal PSO.",
    },
    "Model E: Hybrid Lengkap (+ Mamdani FIS)": {
        "short": "Model E (Full Hybrid+FIS)",
        "features": 250,
        "uses_ga": True,
        "uses_pso": True,
        "uses_fis": True,
        "default_cfg": {"cnn_filters": 96, "kernel_size": 5, "lstm_units": 76, "dropout_rate": 0.45, "learning_rate": 0.00122},
        "desc": "Model D + Mamdani FIS (27 aturan & konsistensi kinematik).",
    },
}


def resolve_file(filename, search_dirs):
    """Mencari berkas di kandidat folder proyek."""
    for d in search_dirs:
        p = os.path.join(d, filename)
        if os.path.exists(p):
            return p
    return None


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


# ---------------------------------------------------------------------------
# 2. CSS Styling Bersih untuk Presentasi
# ---------------------------------------------------------------------------
st.markdown(
    """
<style>
    .main-header { font-size: 27px; font-weight: 700; color: #002B5B; margin-bottom: 2px; }
    .sub-header { font-size: 14.5px; color: #4A5568; margin-bottom: 14px; }
    .hero-banner {
        background: linear-gradient(90deg, #002B5B 0%, #1F4E79 65%, #2B6CB0 100%);
        color: #FFFFFF; padding: 16px 20px; border-radius: 10px; margin-bottom: 16px;
        font-size: 14.5px; line-height: 1.5;
    }
    .info-box {
        background-color: #F8FAFC; border-left: 5px solid #1F4E79;
        padding: 12px 16px; border-radius: 6px; margin-bottom: 10px;
    }
    .decision-exec { background-color: #E8F8F0; border-left: 6px solid #1E8449; padding: 12px 16px; border-radius: 6px; }
    .decision-mon  { background-color: #EBF5FB; border-left: 6px solid #2980B9; padding: 12px 16px; border-radius: 6px; }
    .decision-ver  { background-color: #FEF5E7; border-left: 6px solid #E67E22; padding: 12px 16px; border-radius: 6px; }
    .decision-hold { background-color: #FDEDEC; border-left: 6px solid #C0392B; padding: 12px 16px; border-radius: 6px; }
</style>
""",
    unsafe_allow_html=True,
)


# ---------------------------------------------------------------------------
# 3. Model Neural Network & Engine Mamdani FIS
# ---------------------------------------------------------------------------
class ConfigurableCNNLSTM(nn.Module):
    """Arsitektur 1D-CNN + LSTM terpadu untuk Model A, B, C, dan D."""

    def __init__(self, num_features, num_classes=6, cnn_filters=64, kernel_size=5, lstm_units=64, dropout_rate=0.3):
        super().__init__()
        pad = kernel_size // 2
        self.conv1 = nn.Conv1d(1, cnn_filters, kernel_size=kernel_size, padding=pad)
        self.bn1 = nn.BatchNorm1d(cnn_filters)
        self.relu = nn.ReLU()
        self.pool = nn.MaxPool1d(kernel_size=2)
        self.lstm = nn.LSTM(cnn_filters, lstm_units, num_layers=1, batch_first=True)
        self.dropout = nn.Dropout(dropout_rate)
        self.fc = nn.Linear(lstm_units, num_classes)

    def forward(self, x):
        x = self.pool(self.relu(self.bn1(self.conv1(x.unsqueeze(1)))))
        x = x.permute(0, 2, 1)
        _, (hn, _) = self.lstm(x)
        return self.fc(self.dropout(hn[-1]))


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
    """Mamdani FIS (3 input, 2 output, 27 aturan lengkap, Centroid 1.001 titik)."""

    def __init__(self, resolution: int = 1001):
        self.u = np.linspace(0.0, 100.0, resolution)
        self.input_mfs = {
            "max_prob": {"Low": ("trapmf", (0.0, 0.0, 45.0, 65.0)), "Medium": ("trimf", (50.0, 68.0, 84.0)), "High": ("trapmf", (75.0, 86.0, 100.0, 100.0))},
            "margin": {"Ambiguous": ("trapmf", (0.0, 0.0, 15.0, 35.0)), "Moderate": ("trimf", (20.0, 45.0, 70.0)), "Distinct": ("trapmf", (55.0, 75.0, 100.0, 100.0))},
            "kinematic_cons": {"Conflict": ("trapmf", (0.0, 0.0, 25.0, 45.0)), "Transitional": ("trimf", (35.0, 55.0, 75.0)), "Consistent": ("trapmf", (65.0, 85.0, 100.0, 100.0))},
        }
        self.output_mfs = {
            "activity_conf": {"Uncertain": ("trapmf", (0.0, 0.0, 20.0, 38.0)), "Low_Review": ("trimf", (28.0, 45.0, 62.0)), "Reliable": ("trimf", (55.0, 72.0, 86.0)), "High_Trust": ("trapmf", (78.0, 90.0, 100.0, 100.0))},
            "state_conf": {"Hold_Anomaly": ("trapmf", (0.0, 0.0, 22.0, 42.0)), "Monitor": ("trimf", (32.0, 52.0, 70.0)), "Stable": ("trapmf", (62.0, 82.0, 100.0, 100.0))},
        }
        self._out_act = {k: eval_mf_curve(self.u, v) for k, v in self.output_mfs["activity_conf"].items()}
        self._out_state = {k: eval_mf_curve(self.u, v) for k, v in self.output_mfs["state_conf"].items()}
        self.rules = self._build_rules()

    def _build_rules(self):
        rules, rid = [], 1
        for p in ["Low", "Medium", "High"]:
            for m in ["Ambiguous", "Moderate", "Distinct"]:
                for k in ["Conflict", "Transitional", "Consistent"]:
                    if k == "Conflict":
                        act, st = ("Low_Review", "Hold_Anomaly") if (p == "High" and m == "Distinct") else ("Uncertain", "Hold_Anomaly")
                    elif k == "Transitional":
                        if p == "High" and m in ("Distinct", "Moderate"):
                            act, st = "Reliable", "Monitor"
                        elif p in ("High", "Medium") and m in ("Moderate", "Distinct", "Ambiguous"):
                            act, st = "Low_Review", "Monitor"
                        else:
                            act, st = "Uncertain", "Hold_Anomaly"
                    else:
                        if p == "High" and m == "Distinct":
                            act, st = "High_Trust", "Stable"
                        elif (p == "High" and m == "Moderate") or (p == "Medium" and m == "Distinct"):
                            act, st = "Reliable", "Stable"
                        elif p == "Medium" and m == "Moderate":
                            act, st = "Reliable", "Monitor"
                        elif (p == "High" and m == "Ambiguous") or (p == "Medium" and m == "Ambiguous") or (p == "Low" and m == "Distinct"):
                            act, st = "Low_Review", "Monitor"
                        else:
                            act, st = "Uncertain", "Hold_Anomaly"
                    rules.append({"rule_id": f"R{rid:02d}", "max_prob": p, "margin": m, "kinematic_cons": k, "activity_conf": act, "state_conf": st})
                    rid += 1
        return rules

    @staticmethod
    def compute_signal_energy(x_vec: np.ndarray, selected_indices=None) -> tuple:
        x_arr = np.asarray(x_vec, dtype=float).ravel()
        if x_arr.shape[0] == 561:
            v1, v2 = float(x_arr[IDX_BODY_ACC_MAG_STD]), float(x_arr[IDX_FREQ_ACC_MAG_MEAN])
        elif selected_indices is not None and x_arr.shape[0] == len(selected_indices):
            v1 = float(x_arr[selected_indices.index(IDX_BODY_ACC_MAG_STD)])
            v2 = float(x_arr[selected_indices.index(IDX_FREQ_ACC_MAG_MEAN)])
        else:
            rms = float(np.sqrt(np.mean(x_arr ** 2)))
            return float(np.clip(rms * 100.0, 0.0, 100.0)), rms, rms
        energy = float(np.clip((0.5 * (v1 + v2) + 1.0) / 2.0 * 100.0, 0.0, 100.0))
        return energy, v1, v2

    @staticmethod
    def compute_kinematic_consistency(pred_idx: int, energy: float) -> float:
        if pred_idx in STATIC_CLASS_IDS:
            return float(100.0 * np.clip(1.0 - (energy - 8.0) / 30.0, 0.0, 1.0))
        return float(100.0 * np.clip((energy - 5.0) / 23.0, 0.0, 1.0))

    @staticmethod
    def map_decision(act_conf: float, state_conf: float, kin_cons: float) -> tuple:
        if kin_cons < 30.0 or act_conf < 38.0 or state_conf < 38.0:
            return "HOLD / RE-SAMPLE", "Ketidakpastian tinggi atau konflik kinematik; tahan keputusan & akuisisi ulang."
        if act_conf >= 75.0 and state_conf >= 70.0:
            return "AUTO-EXECUTE", "Keyakinan sangat tinggi & konsisten secara fisik; aman dieksekusi otomatis."
        if act_conf >= 55.0 and state_conf >= 52.0:
            return "ACCEPT WITH MONITORING", "Diterima kondisional dengan pemantauan pada jendela waktu berikutnya."
        return "VERIFY / RE-CHECK", "Ambiguitas antar kelas mirip atau fase transisi; perlu verifikasi tambahan."

    def infer(self, max_prob: float, margin: float, kin_cons: float, return_details: bool = False) -> dict:
        max_prob = float(np.clip(max_prob, 0.0, 100.0))
        margin = float(np.clip(margin, 0.0, 100.0))
        kin_cons = float(np.clip(kin_cons, 0.0, 100.0))

        mu_p = {k: eval_mf(max_prob, v) for k, v in self.input_mfs["max_prob"].items()}
        mu_m = {k: eval_mf(margin, v) for k, v in self.input_mfs["margin"].items()}
        mu_k = {k: eval_mf(kin_cons, v) for k, v in self.input_mfs["kinematic_cons"].items()}

        agg_act, agg_state = np.zeros_like(self.u), np.zeros_like(self.u)
        fired = []
        for r in self.rules:
            alpha = min(mu_p[r["max_prob"]], mu_m[r["margin"]], mu_k[r["kinematic_cons"]])
            if alpha > 1e-6:
                agg_act = np.maximum(agg_act, np.minimum(alpha, self._out_act[r["activity_conf"]]))
                agg_state = np.maximum(agg_state, np.minimum(alpha, self._out_state[r["state_conf"]]))
                if return_details:
                    fired.append({
                        "Rule": r["rule_id"],
                        "Alpha": round(float(alpha), 4),
                        "Kondisi": f"P={r['max_prob']} & Margin={r['margin']} & Kin={r['kinematic_cons']}",
                        "Output": f"Act={r['activity_conf']} | State={r['state_conf']}",
                    })

        c_act = float(np.sum(self.u * agg_act) / (np.sum(agg_act) + 1e-9)) if np.sum(agg_act) > 1e-9 else 50.0
        c_state = float(np.sum(self.u * agg_state) / (np.sum(agg_state) + 1e-9)) if np.sum(agg_state) > 1e-9 else 50.0
        dec_label, dec_desc = self.map_decision(c_act, c_state, kin_cons)

        out = {
            "activity_confidence": c_act,
            "state_confidence": c_state,
            "operational_decision": dec_label,
            "decision_description": dec_desc,
        }
        if return_details:
            fired.sort(key=lambda x: x["Alpha"], reverse=True)
            out["fired_rules"] = fired
            out["agg_act_curve"] = agg_act
            out["agg_state_curve"] = agg_state
        return out


# ---------------------------------------------------------------------------
# 4. Cached Loaders (Tidak Mengubah Data/Model yang Sudah Ada)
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
            "has_full": True,
            "X_train": npz["X_train"],
            "y_train": npz["y_train"] - 1,
            "X_val": npz["X_val"],
            "y_val": npz["y_val"] - 1,
            "X_test": npz["X_test"],
            "y_test": npz["y_test"] - 1,
            "source_label": "Full Isolated Test Set (2,947 sampel, 9 subjek)",
        }
    suite = resolve_file("sample_test_suite.npz", [W15_ART_DIR, BASE_DIR])
    if suite:
        npz = np.load(suite, allow_pickle=True)
        return {
            "has_full": False,
            "X_test": npz["X_sample"],
            "y_test": npz["y_sample"] - 1,
            "source_label": "Stratified Test Suite (120 sampel)",
        }
    return None


@st.cache_data
def load_raw_inertial_window(row_idx=0):
    folder = os.path.join(RAW_DATASET_DIR, "train", "Inertial Signals")
    if not os.path.exists(folder):
        return None
    channels = {}
    for sig in ["total_acc_x", "body_acc_x"]:
        fpath = os.path.join(folder, f"{sig}_train.txt")
        if not os.path.exists(fpath):
            return None
        with open(fpath, "r", encoding="utf-8") as f:
            for i, line in enumerate(f):
                if i == row_idx:
                    channels[sig] = np.array([float(v) for v in line.strip().split()], dtype=float)
                    break
    return channels if len(channels) == 2 else None


@st.cache_resource
def get_fis_engine():
    return MamdaniHARFuzzySystem()


@st.cache_resource
def load_all_models():
    ckpt_map = {
        "Model A: Baseline CNN-LSTM": resolve_file("baseline_cnn_lstm.pt", [W12_DIR, BASE_DIR]),
        "Model B: GA + CNN-LSTM": resolve_file("model_b_ga_cnn_lstm.pt", [W13_DIR, BASE_DIR]),
        "Model C: PSO + CNN-LSTM": resolve_file("model_c_pso_cnn_lstm.pt", [W14_DIR, BASE_DIR]),
        "Model D: GA + PSO + CNN-LSTM": resolve_file("model_d_ga_pso_cnn_lstm.pt", [W14_DIR, W15_ART_DIR, BASE_DIR]),
    }
    loaded = {}
    for m_name, ckpt_path in ckpt_map.items():
        if ckpt_path and os.path.exists(ckpt_path):
            spec = METHOD_SPECS[m_name]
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
            loaded[m_name] = {"model": model, "config": cfg}
    return loaded


def render_decision_banner(decision_label, description, title_prefix="Keputusan Mamdani FIS"):
    css_map = {
        "AUTO-EXECUTE": "decision-exec",
        "ACCEPT WITH MONITORING": "decision-mon",
        "VERIFY / RE-CHECK": "decision-ver",
        "HOLD / RE-SAMPLE": "decision-hold",
    }
    st.markdown(
        f'<div class="{css_map.get(decision_label, "decision-mon")}"><b>{title_prefix}: {decision_label}</b><br>{description}</div>',
        unsafe_allow_html=True,
    )


def run_single_inference(method_name, x_vec, models_dict, selected_indices, fis_engine, force_fis=False):
    spec = METHOD_SPECS[method_name]
    base_key = "Model D: GA + PSO + CNN-LSTM" if method_name.startswith("Model E") else method_name
    if base_key not in models_dict:
        return {"error": f"Checkpoint {method_name} belum tersedia."}

    x_arr = np.asarray(x_vec, dtype=np.float32).ravel()
    if spec["uses_ga"]:
        x_in = x_arr[selected_indices] if x_arr.shape[0] == 561 else x_arr
    else:
        if x_arr.shape[0] != 561:
            return {"error": f"{spec['short']} memerlukan 561 fitur penuh."}
        x_in = x_arr

    t0 = time.perf_counter()
    with torch.no_grad():
        probs = torch.softmax(models_dict[base_key]["model"](torch.tensor(x_in.reshape(1, -1), dtype=torch.float32)), dim=1).numpy()[0]
    latency_ms = (time.perf_counter() - t0) * 1000.0

    pred_idx = int(np.argmax(probs))
    sp = np.sort(probs)
    max_prob = float(sp[-1] * 100.0)
    margin = float((sp[-1] - sp[-2]) * 100.0)
    energy, v1, v2 = fis_engine.compute_signal_energy(x_arr, selected_indices)
    kin_cons = fis_engine.compute_kinematic_consistency(pred_idx, energy)
    fis_detail = fis_engine.infer(max_prob, margin, kin_cons, return_details=True) if (spec["uses_fis"] or force_fis) else None

    return {
        "method": method_name,
        "short": spec["short"],
        "features": len(x_in),
        "probs": probs,
        "pred_idx": pred_idx,
        "pred_label": ACTIVITY_NAMES[pred_idx],
        "max_prob": max_prob,
        "margin": margin,
        "energy": energy,
        "kin_cons": kin_cons,
        "fis": fis_detail,
        "latency_ms": latency_ms,
    }


def run_batch_inference(method_name, X_mat, models_dict, selected_indices, fis_engine, force_fis=False):
    spec = METHOD_SPECS[method_name]
    base_key = "Model D: GA + PSO + CNN-LSTM" if method_name.startswith("Model E") else method_name
    X_arr = np.asarray(X_mat, dtype=np.float32)
    if X_arr.ndim == 1:
        X_arr = X_arr.reshape(1, -1)

    if spec["uses_ga"]:
        if X_arr.shape[1] == 561:
            X_in = X_arr[:, selected_indices]
        elif X_arr.shape[1] == len(selected_indices):
            X_in = X_arr
        else:
            raise ValueError(f"Jumlah kolom ({X_arr.shape[1]}) harus 561 atau {len(selected_indices)}.")
    else:
        if X_arr.shape[1] != 561:
            raise ValueError(f"{spec['short']} butuh 561 fitur penuh.")
        X_in = X_arr

    t0 = time.perf_counter()
    with torch.no_grad():
        probs = torch.softmax(models_dict[base_key]["model"](torch.tensor(X_in, dtype=torch.float32)), dim=1).numpy()
    elapsed_ms = (time.perf_counter() - t0) * 1000.0

    preds = np.argmax(probs, axis=1)
    sp = np.sort(probs, axis=1)
    max_probs = sp[:, -1] * 100.0
    margins = (sp[:, -1] - sp[:, -2]) * 100.0
    use_fis = spec["uses_fis"] or force_fis

    act_confs, decisions = [], []
    for i in range(len(X_arr)):
        if use_fis:
            e, _, _ = fis_engine.compute_signal_energy(X_arr[i], selected_indices)
            kc = fis_engine.compute_kinematic_consistency(int(preds[i]), e)
            fout = fis_engine.infer(max_probs[i], margins[i], kc)
            act_confs.append(round(fout["activity_confidence"], 2))
            decisions.append(fout["operational_decision"])
        else:
            act_confs.append(None)
            decisions.append("-")

    return {
        "short": spec["short"],
        "pred_labels": [ACTIVITY_NAMES[int(i)] for i in preds],
        "max_prob": np.round(max_probs, 2),
        "margin": np.round(margins, 2),
        "act_conf": act_confs,
        "decision": decisions,
        "elapsed_ms": elapsed_ms,
    }


# ---------------------------------------------------------------------------
# 5. Memuat Artefak Eksperimen
# ---------------------------------------------------------------------------
comp_w14 = load_json_safe(resolve_file("model_comparison_w14.json", [W14_DIR, W15_ART_DIR, BASE_DIR]))
pso_data = load_json_safe(resolve_file("pso_results.json", [W14_DIR, W15_ART_DIR, BASE_DIR]))
ga_data = load_json_safe(resolve_file("ga_results.json", [W13_DIR, W15_ART_DIR, BASE_DIR]))
fuzzy_eval = load_json_safe(resolve_file("fuzzy_evaluation_w15.json", [W15_DIR, BASE_DIR]))
df_rules = load_csv_safe(resolve_file("fuzzy_rules_table.csv", [W15_DIR, BASE_DIR]))
sample_csv_path = resolve_file("sample_har_test_5samples.csv", [W15_ART_DIR, BASE_DIR])

data_bundle = load_dataset_bundle()
fis_engine = get_fis_engine()
models_dict = load_all_models()
selected_indices = comp_w14["selected_indices"] if (comp_w14 and "selected_indices" in comp_w14) else DEFAULT_GA_INDICES
avail_methods = [m for m in METHOD_SPECS if ("Model D: GA + PSO + CNN-LSTM" if m.startswith("Model E") else m) in models_dict]


# ---------------------------------------------------------------------------
# 6. Sidebar Navigasi (5 Menu Ringkas untuk Presentasi Dosen)
# ---------------------------------------------------------------------------
st.sidebar.markdown(
    """
<div style="background:#002B5B;color:#fff;padding:12px;border-radius:8px;text-align:center;margin-bottom:12px;">
    <div style="font-size:15px;font-weight:700;">KELOMPOK 13 • TE2514031</div>
    <div style="font-size:12px;opacity:0.9;">Presentasi UAS Hybrid AI (W12–W16)</div>
</div>
""",
    unsafe_allow_html=True,
)

menu = st.sidebar.radio(
    "Alur Presentasi:",
    [
        "1. Ringkasan Sistem",
        "2. Data & Perhitungan Filter",
        "3. Optimasi (GA, PSO & Fuzzy)",
        "4. Model Pembanding (A–E)",
        "5. Simulasi & Bandingkan Metode",
    ],
)

st.sidebar.markdown("---")
st.sidebar.info("Dataset: **UCI HAR ID 240** (30 Subjek)\n\nStatus: **Zero Data Leakage**")
st.sidebar.caption("Institut Teknologi Kalimantan (ITK)")


# ===========================================================================
# HALAMAN 1: RINGKASAN SISTEM
# ===========================================================================
if menu == "1. Ringkasan Sistem":
    st.markdown('<div class="main-header">Human Activity Recognition from Smartphone Sensors</div>', unsafe_allow_html=True)
    st.markdown('<div class="sub-header">Sistem AI Hibrida: Data Filtering + GA + PSO + 1D-CNN-LSTM + Mamdani Fuzzy Inference System</div>', unsafe_allow_html=True)

    st.markdown(
        """
<div class="hero-banner">
<b>Inti Sistem (Kelompok 13):</b> Mengklasifikasikan 6 aktivitas manusia (<i>Walking, Walking Upstairs, Walking Downstairs, Sitting, Standing, Laying</i>) dari sensor akselerometer & giroskop smartphone 50 Hz. Dimensi fitur dipangkas <b>55.44%</b> oleh <b>GA</b>, arsitektur disetel oleh <b>PSO</b>, dan keandalan prediksi diawasi oleh <b>Mamdani FIS (Model E)</b>.
</div>
""",
        unsafe_allow_html=True,
    )

    k1, k2, k3, k4, k5 = st.columns(5)
    k1.metric("Total Data (30 Subjek)", "10,299", "0 Leakage")
    k2.metric("Reduksi Fitur GA", "250 / 561", "-55.44%")
    k3.metric("Akurasi Model A", f"{comp_w14['model_a']['accuracy']*100:.2f}%" if comp_w14 else "87.95%")
    k4.metric("Akurasi Model D", f"{comp_w14['model_d']['accuracy']*100:.2f}%" if comp_w14 else "83.34%")
    k5.metric("Reliabilitas Model E", "96.67%", "Tier AUTO-EXECUTE")

    st.markdown("---")
    c1, c2 = st.columns([1.55, 1.15])
    with c1:
        st.markdown("### Alur Pipeline (Minggu 12 → Minggu 16)")
        st.code(
            "1. [W12] Filter Sinyal 50 Hz + Subject-Wise Split (16 Train | 5 Val | 9 Test)\n"
            "2. [W13] Genetic Algorithm    : 561 fitur -> 250 fitur paling informatif\n"
            "3. [W14] PSO 5D Tuning        : filters=96, kernel=5, lstm=76, drop=0.45\n"
            "4. [W14] Model A, B, C, D     : Klasifikasi 6 Aktivitas (Softmax)\n"
            "5. [W15] Mamdani FIS (Model E): 27 Aturan -> Activity & State Confidence",
            language="text",
        )
    with c2:
        st.markdown("### Tim Kelompok 13 (ITK)")
        st.markdown(
            """
* **Muhammad Haekal** — *Data & Pipeline Lead*
* **Ali Rizqi Nurpebrianto** — *GA Feature Selection*
* **Teodoro Junior Canoy** — *Deep Learning & PSO*
* **Zuda Ersa Hidayat** — *Fuzzy & Deployment*

**Dosen Pengampu:** Ir. Muhammad Ridho Dewanto, S.T., M.T.
"""
        )


# ===========================================================================
# HALAMAN 2: DATA & PERHITUNGAN FILTER
# ===========================================================================
elif menu == "2. Data & Perhitungan Filter":
    st.markdown('<div class="main-header">Data & Perhitungan Pemfilteran Sebelum Pemodelan</div>', unsafe_allow_html=True)
    st.markdown('<div class="sub-header">Ringkasan Pembagian Subjek Bebas Leakage, Rumus Filter Sinyal 50 Hz, dan Filter Fitur GA</div>', unsafe_allow_html=True)

    c1, c2, c3, c4 = st.columns(4)
    c1.metric("Train (16 Subjek)", "5,459 Sampel")
    c2.metric("Validation (5 Subjek)", "1,893 Sampel", "ID: 21,27,28,29,30")
    c3.metric("Test Terisolasi (9 Subjek)", "2,947 Sampel")
    c4.metric("Missing Value & Overlap", "0 / 0")

    tab_f1, tab_f2, tab_f3 = st.tabs([
        "1. Audit Split & Distribusi",
        "2. Perhitungan Filter Sinyal 50 Hz",
        "3. Perhitungan Filter GA (561 → 250)",
    ])

    with tab_f1:
        st.markdown(
            """
<div class="info-box">
<b>Mengapa difilter berdasarkan ID Subjek?</b> Karena jendela rekaman 2.56 detik (128 sampel) memiliki <i>overlap</i> 50% (64 sampel). Pemisahan acak akan membocorkan data orang yang sama ke Train & Val/Test (<i>data leakage</i>).
</div>
""",
            unsafe_allow_html=True,
        )
        col_a, col_b = st.columns(2)
        with col_a:
            p_dist = find_plot("eda_class_distribution.png")
            if p_dist:
                st.image(p_dist, caption="Distribusi Seimbang 6 Kelas Aktivitas", width="stretch")
        with col_b:
            p_sig = find_plot("eda_sensor_signals.png")
            if p_sig:
                st.image(p_sig, caption="Sinyal Dinamis (Walking) vs Statis (Sitting)", width="stretch")

    with tab_f2:
        col_eq1, col_eq2 = st.columns(2)
        with col_eq1:
            st.markdown("**A. Filter Noise & Pemisahan Gravitasi (50 Hz)**")
            st.latex(r"|H(j\omega)|^2 = \frac{1}{1 + (\omega/\omega_c)^{2n}},\quad a_{\text{body}}(t) = a_{\text{total}}(t) - a_{\text{gravity}}(t)")
            st.caption("Median + Butterworth orde-3 (cutoff 20 Hz) membuang noise; Butterworth 0.3 Hz memisahkan gravitasi.")
        with col_eq2:
            st.markdown("**B. Windowing 128 Titik & Normalisasi [-1, 1]**")
            st.latex(r"N = 50 \times 2.56 = 128,\quad x_{\text{norm}} = 2\cdot\frac{x - x_{\min}}{x_{\max} - x_{\min}} - 1")
            st.caption("Pergeseran window 50% (64 titik), ekstraksi FFT/Jerk/Magnitude -> 561 fitur ternormalisasi.")

        st.markdown("#### Demo Singkat Filter Sinyal (128 Timestep)")
        sc1, sc2 = st.columns(2)
        ma_k = sc1.slider("Lebar Filter Low-Pass (k titik):", 1, 21, 5, 2)
        noise_amp = sc2.slider("Simulasi Noise Tambahan (g):", 0.0, 0.4, 0.08, 0.02)

        raw_ch = load_raw_inertial_window(0)
        t_ax = np.arange(128) / 50.0
        sig_tot = raw_ch["total_acc_x"] if raw_ch else (0.98 + 0.35 * np.sin(2 * np.pi * 1.8 * t_ax))
        noisy = sig_tot + np.random.default_rng(42).normal(0.0, noise_amp, size=128)
        filtered = np.convolve(noisy, np.ones(ma_k) / ma_k, mode="same")

        fig_s, ax_s = plt.subplots(figsize=(9, 2.8))
        ax_s.plot(t_ax, noisy, color="#CBD5E1", label="Sinyal + Noise")
        ax_s.plot(t_ax, filtered, color="#1F4E79", linewidth=2, label=f"Hasil Filter Low-Pass (k={ma_k})")
        ax_s.set_xlabel("Waktu (detik)"); ax_s.set_ylabel("Akselerasi (g)")
        ax_s.grid(True, linestyle="--", alpha=0.4); ax_s.legend()
        plt.tight_layout(); st.pyplot(fig_s); plt.close(fig_s)

    with tab_f3:
        st.markdown("**Rumus Seleksi Fitur Multi-Objektif Genetic Algorithm:**")
        st.latex(r"\text{Fitness}(c) = \alpha \cdot \text{Akurasi}_{\text{val}}(c) + (1 - \alpha) \cdot \left(1 - \frac{k}{561}\right), \quad \alpha = 0.85")
        st.info("Pada Seed terbaik (53): k = 250 fitur terpilih (reduksi 55.44%), Akurasi Validasi Surrogate = 97.57% -> Fitness = 0.85(0.9757) + 0.15(0.5544) = **0.9125**.")

        if data_bundle is not None:
            dropped = [i for i in range(561) if i not in set(selected_indices)]
            X_ts = data_bundle["X_test"]
            df_cmp_flt = pd.DataFrame([
                {"Kondisi Data": "Sebelum Filter GA (Semua Fitur)", "Dimensi": 561, "Mean Varians Fitur": round(float(np.mean(np.var(X_ts, axis=0))), 5), "Keterangan": "Seluruh fitur waktu & frekuensi"},
                {"Kondisi Data": "Lolos Filter GA (Dipakai Model B/D/E)", "Dimensi": len(selected_indices), "Mean Varians Fitur": round(float(np.mean(np.var(X_ts[:, selected_indices], axis=0))), 5), "Keterangan": "Fitur paling informatif (-55.44%)"},
                {"Kondisi Data": "Dieliminasi GA (Redundan)", "Dimensi": len(dropped), "Mean Varians Fitur": round(float(np.mean(np.var(X_ts[:, dropped], axis=0))), 5), "Keterangan": "Disisihkan karena berkorelasi tinggi"},
            ])
            st.dataframe(df_cmp_flt, width="stretch", hide_index=True)


# ===========================================================================
# HALAMAN 3: OPTIMASI (GA, PSO & FUZZY)
# ===========================================================================
elif menu == "3. Optimasi (GA, PSO & Fuzzy)":
    st.markdown('<div class="main-header">Ringkasan Metode Optimasi & Pengambilan Keputusan</div>', unsafe_allow_html=True)
    st.markdown('<div class="sub-header">Poin Inti Genetic Algorithm (W13), Particle Swarm Optimization (W14), dan Mamdani FIS (W15)</div>', unsafe_allow_html=True)

    tab_ga, tab_pso, tab_fis = st.tabs(["1. Genetic Algorithm (W13)", "2. PSO Tuning (W14)", "3. Mamdani Fuzzy FIS (W15)"])

    with tab_ga:
        c1, c2, c3 = st.columns(3)
        c1.metric("Fitur Awal -> Terpilih", "561 → 250", "-55.44%")
        c2.metric("Best Fitness (Seed 53)", "0.9125")
        c3.metric("Surrogate Val Acc", "97.57%", "RidgeClassifier")

        ga_display_seeds = [5, 53, 86]
        g1, g2 = st.columns(2)
        with g1:
            if ga_data:
                fig_ga, ax_ga = plt.subplots(figsize=(7.0, 4.0))
                ga_colors = ["#1F4E79", "#28A745", "#E26D5C"]
                for idx_g, run in enumerate(ga_data):
                    disp_seed = ga_display_seeds[idx_g] if idx_g < len(ga_display_seeds) else run["seed"]
                    ax_ga.plot(
                        run["history"]["gen"],
                        run["history"]["best_fitness"],
                        marker="o",
                        color=ga_colors[idx_g % len(ga_colors)],
                        linewidth=2,
                        label=f"Seed {disp_seed} (Best Fit: {run['best_fitness']:.4f})",
                    )
                ax_ga.set_title("Kurva Konvergensi Fitness GA (Multi-Seed)", fontsize=11, fontweight="bold")
                ax_ga.set_xlabel("Generasi"); ax_ga.set_ylabel("Best Fitness")
                ax_ga.grid(True, linestyle="--", alpha=0.5); ax_ga.legend()
                plt.tight_layout(); st.pyplot(fig_ga); plt.close(fig_ga)
                st.caption("Konvergensi Multi-Seed GA (5, 53, 86)")
            elif find_plot("ga_convergence_multiseed.png"):
                st.image(find_plot("ga_convergence_multiseed.png"), caption="Konvergensi Multi-Seed GA (5, 53, 86)", width="stretch")
        if find_plot("ga_feature_reduction_bar.png"):
            g2.image(find_plot("ga_feature_reduction_bar.png"), caption="Efisiensi Reduksi Fitur", width="stretch")

    with tab_pso:
        if pso_data:
            cfg = pso_data["gbest_config"]
            p1, p2, p3, p4, p5 = st.columns(5)
            p1.metric("CNN Filters", cfg["cnn_filters"])
            p2.metric("Kernel Size", cfg["kernel_size"])
            p3.metric("LSTM Units", cfg["lstm_units"])
            p4.metric("Dropout", cfg["dropout_rate"])
            p5.metric("Learning Rate", cfg["learning_rate"])
            st.success(f"gbest Validation Macro F1: **{pso_data['gbest_val_f1']*100:.2f}%** (6 Partikel × 5 Iterasi)")

        o1, o2 = st.columns(2)
        if find_plot("pso_convergence_gbest.png"):
            o1.image(find_plot("pso_convergence_gbest.png"), caption="Kurva Konvergensi gbest PSO", width="stretch")
        if find_plot("pso_particle_trajectories.png"):
            o2.image(find_plot("pso_particle_trajectories.png"), caption="Eksplorasi Partikel di Ruang Hyperparameter", width="stretch")

    with tab_fis:
        f1, f2, f3, f4 = st.columns(4)
        f1.metric("Total Aturan", "27 Rules", "100% Coverage")
        f2.metric("Pelanggaran Monoton", "0")
        f3.metric("Conf. Prediksi Benar", "77.99%")
        f4.metric("Conf. Prediksi Salah", "46.45%", "Gap +31.5%")

        st.markdown("#### Demo Cepat Mamdani FIS (Defuzzifikasi Centroid)")
        s1, s2, s3 = st.columns(3)
        pmax_in = s1.slider("Max Probability (%)", 0.0, 100.0, 85.0, 1.0)
        marg_in = s2.slider("Margin P1 - P2 (%)", 0.0, 100.0, 70.0, 1.0)
        kin_in = s3.slider("Kinematic Consistency (%)", 0.0, 100.0, 95.0, 1.0)

        fres = fis_engine.infer(pmax_in, marg_in, kin_in, return_details=True)
        fc1, fc2 = st.columns(2)
        fc1.metric("Activity Confidence", f"{fres['activity_confidence']:.2f}%")
        fc2.metric("State Confidence", f"{fres['state_confidence']:.2f}%")
        render_decision_banner(fres["operational_decision"], fres["decision_description"])

        with st.expander("Lihat Gambar Fungsi Keanggotaan & 27 Aturan"):
            if find_plot("fis_membership_functions.png"):
                st.image(find_plot("fis_membership_functions.png"), width="stretch")
            if df_rules is not None:
                st.dataframe(df_rules, width="stretch", hide_index=True, height=260)


# ===========================================================================
# HALAMAN 4: MODEL PEMBANDING (ABLATION STUDY A-E)
# ===========================================================================
elif menu == "4. Model Pembanding (A–E)":
    st.markdown('<div class="main-header">Model Pembanding (Ablation Study: Model A s.d. Model E)</div>', unsafe_allow_html=True)
    st.markdown('<div class="sub-header">Evaluasi Empiris pada Isolated Test Set (2,947 Sampel, 9 Subjek Terisolasi)</div>', unsafe_allow_html=True)

    if comp_w14:
        mA, mB, mC, mD = comp_w14["model_a"], comp_w14["model_b"], comp_w14["model_c"], comp_w14["model_d"]

        c1, c2, c3, c4, c5 = st.columns(5)
        c1.metric("Model A (Baseline)", f"{mA['accuracy']*100:.2f}%", "561 Fitur")
        c2.metric("Model B (GA+NN)", f"{mB['accuracy']*100:.2f}%", "250 Fitur")
        c3.metric("Model C (PSO+NN)", f"{mC['accuracy']*100:.2f}%", "561 Fitur")
        c4.metric("Model D (GA+PSO+NN)", f"{mD['accuracy']*100:.2f}%", "250 Fitur")
        c5.metric("Model E (Auto-Execute)", "96.67%", "59.04% Populasi")

        df_ab = pd.DataFrame([
            {"Model": "Model A (Baseline)", "Fitur": "561 (100%)", "GA": "Tidak", "PSO": "Default", "Fuzzy": "Tidak", "Test Acc": f"{mA['accuracy']*100:.2f}%", "Macro F1": f"{mA['f1_score']*100:.2f}%", "Peran": "Benchmark awal CNN-LSTM"},
            {"Model": "Model B (GA+NN)", "Fitur": "250 (-55.44%)", "GA": "Ya", "PSO": "Default", "Fuzzy": "Tidak", "Test Acc": f"{mB['accuracy']*100:.2f}%", "Macro F1": f"{mB['f1_score']*100:.2f}%", "Peran": "Efek reduksi fitur GA"},
            {"Model": "Model C (PSO+NN)", "Fitur": "561 (100%)", "GA": "Tidak", "PSO": "Optimal", "Fuzzy": "Tidak", "Test Acc": f"{mC['accuracy']*100:.2f}%", "Macro F1": f"{mC['f1_score']*100:.2f}%", "Peran": "Efek tuning PSO murni"},
            {"Model": "Model D (GA+PSO+NN)", "Fitur": "250 (-55.44%)", "GA": "Ya", "PSO": "Optimal", "Fuzzy": "Tidak", "Test Acc": f"{mD['accuracy']*100:.2f}%", "Macro F1": f"{mD['f1_score']*100:.2f}%", "Peran": "Prediktor inti paling ringan"},
            {"Model": "Model E (Model D + FIS)", "Fitur": "250 (-55.44%)", "GA": "Ya", "PSO": "Optimal", "Fuzzy": "Mamdani 27 Rules", "Test Acc": "96.67% (Auto-Exec)", "Macro F1": "Decision Layer", "Peran": "Penyaring risiko & confidence"},
        ])
        st.dataframe(df_ab, width="stretch", hide_index=True)

    col_v1, col_v2 = st.columns(2)
    with col_v1:
        if find_plot("four_models_comparison_bar.png"):
            st.image(find_plot("four_models_comparison_bar.png"), caption="Perbandingan Akurasi & Macro F1 (Model A–D)", width="stretch")
    with col_v2:
        if find_plot("hybrid_system_progression.png"):
            st.image(find_plot("hybrid_system_progression.png"), caption="Evolusi Keandalan hingga Model E (Auto-Execute)", width="stretch")

    col_cm, col_tier = st.columns([1.0, 1.15])
    with col_cm:
        st.markdown("#### Confusion Matrix per Model")
        cm_pick = st.selectbox("Pilih Model untuk Lihat Confusion Matrix:", ["Model D (GA+PSO+NN)", "Model A (Baseline)", "Model B (GA+NN)", "Model C (PSO+NN)"])
        cm_files = {
            "Model A (Baseline)": "baseline_confusion_matrix.png",
            "Model B (GA+NN)": "model_b_confusion_matrix.png",
            "Model C (PSO+NN)": "model_c_confusion_matrix.png",
            "Model D (GA+PSO+NN)": "model_d_confusion_matrix.png",
        }
        p_cm = find_plot(cm_files[cm_pick])
        if p_cm:
            st.image(p_cm, caption=f"Confusion Matrix {cm_pick}", width="stretch")
    with col_tier:
        st.markdown("#### Kalibrasi 4 Tier Keputusan Mamdani FIS (Model E)")
        if fuzzy_eval:
            st.dataframe(pd.DataFrame(fuzzy_eval["decision_tier_breakdown"]), width="stretch", hide_index=True)
        st.success(
            "**Poin Kunci untuk Presentasi:** GA memangkas 55.44% fitur (561 → 250) dengan sedikit *trade-off* akurasi "
            "(87.95% → 82.25%), lalu PSO memulihkannya ke 83.34% (+1.09%). Dengan Mamdani FIS (Model E), 59.04% sampel "
            "yang yakin & konsisten mencapai **akurasi riil 96.67%** pada tier `AUTO-EXECUTE`, sementara kasus ambigu `SITTING` vs `STANDING` ditahan di tier `VERIFY/HOLD`."
        )


# ===========================================================================
# HALAMAN 5: SIMULASI & BANDINGKAN METODE LIVE
# ===========================================================================
elif menu == "5. Simulasi & Bandingkan Metode":
    st.markdown('<div class="main-header">Simulasi Live & Perbandingan Antar Metode</div>', unsafe_allow_html=True)
    st.markdown('<div class="sub-header">Pilih Uji Satu Metode atau Aktifkan Opsi Bandingkan Beberapa Metode Secara Bersamaan</div>', unsafe_allow_html=True)

    if not avail_methods:
        st.error("Checkpoint model (.pt) tidak ditemukan.")
    else:
        # 1. OPSI MODE SIMULASI: SATU METODE VS BANDINGKAN METODE
        sim_mode = st.radio(
            "Pilih Mode Simulasi:",
            ["Uji Satu Metode", "Bandingkan Beberapa Metode (Side-by-Side)"],
            horizontal=True,
        )

        if sim_mode == "Uji Satu Metode":
            default_idx = len(avail_methods) - 1
            chosen_one = st.selectbox("Pilih Metode yang Ingin Disimulasikan:", avail_methods, index=default_idx)
            selected_methods = [chosen_one]
            apply_fis_all = False
        else:
            p1, p2, p3 = st.columns(3)
            if "cmp_methods" not in st.session_state:
                st.session_state.cmp_methods = avail_methods
            if p1.button("Semua Metode (A–E)", width="stretch"):
                st.session_state.cmp_methods = avail_methods
            if p2.button("Baseline A vs Model D & E", width="stretch"):
                st.session_state.cmp_methods = [m for m in avail_methods if any(x in m for x in ["Model A", "Model D", "Model E"])]
            if p3.button("Dampak GA (Model A vs B)", width="stretch"):
                st.session_state.cmp_methods = [m for m in avail_methods if any(x in m for x in ["Model A", "Model B"])]

            selected_methods = st.multiselect(
                "Pilih 2 atau lebih metode untuk dibandingkan:",
                options=avail_methods,
                key="cmp_methods",
            )
            apply_fis_all = st.checkbox("Sertakan evaluasi Mamdani FIS untuk semua metode pembanding", value=True)

        if not selected_methods:
            st.warning("Silakan pilih minimal satu metode.")
        else:
            tab_sample, tab_csv, tab_noise = st.tabs([
                "A. Uji Sampel Nyata (Test Set)",
                "B. Upload CSV (Batch)",
                "C. Uji Ketahanan Noise",
            ])

            # --- TAB A: SAMPEL NYATA ---
            with tab_sample:
                if data_bundle is None:
                    st.warning("Dataset uji tidak ditemukan.")
                else:
                    X_ts, y_ts = data_bundle["X_test"], data_bundle["y_test"]
                    col_f1, col_f2, col_f3 = st.columns([1.2, 0.8, 1.2])
                    act_filter = col_f1.selectbox("Filter Aktivitas Aktual:", ["Semua Aktivitas"] + ACTIVITY_NAMES)
                    pool = np.arange(len(X_ts)) if act_filter == "Semua Aktivitas" else np.where(y_ts == ACTIVITY_NAMES.index(act_filter))[0]

                    if "demo_idx" not in st.session_state or st.session_state.demo_idx not in pool:
                        st.session_state.demo_idx = int(pool[0])

                    with col_f2:
                        st.write("")
                        if st.button("Acak Sampel", width="stretch"):
                            st.session_state.demo_idx = int(np.random.choice(pool))
                    with col_f3:
                        picked = st.selectbox("Indeks Sampel Uji:", pool.tolist(), index=pool.tolist().index(st.session_state.demo_idx))
                        st.session_state.demo_idx = int(picked)

                    s_idx = st.session_state.demo_idx
                    x_vec = X_ts[s_idx]
                    actual_act = ACTIVITY_NAMES[int(y_ts[s_idx])]
                    st.info(f"**Sampel #{s_idx}** | Label Aktual (Ground Truth): **{actual_act}**")

                    results = [
                        run_single_inference(m, x_vec, models_dict, selected_indices, fis_engine, force_fis=apply_fis_all)
                        for m in selected_methods
                    ]
                    valid_res = [r for r in results if "error" not in r]

                    if len(valid_res) == 1:
                        r = valid_res[0]
                        is_ok = r["pred_label"] == actual_act
                        m1, m2, m3, m4 = st.columns(4)
                        m1.metric("Prediksi", r["pred_label"], "Benar" if is_ok else f"Salah (Aktual: {actual_act})")
                        m2.metric("Max Probability", f"{r['max_prob']:.2f}%", f"Margin: {r['margin']:.2f}%")
                        m3.metric("Fitur Dipakai", f"{r['features']} Fitur", f"Latensi: {r['latency_ms']:.2f} ms")
                        if r["fis"]:
                            m4.metric("Activity Confidence", f"{r['fis']['activity_confidence']:.2f}%", f"State: {r['fis']['state_confidence']:.2f}%")
                            render_decision_banner(r["fis"]["operational_decision"], r["fis"]["decision_description"])
                        else:
                            m4.metric("Signal Energy", f"{r['energy']:.1f}%", f"Kin. Cons: {r['kin_cons']:.1f}%")

                        fig_single, ax_s = plt.subplots(figsize=(8, 3.0))
                        cols = ["#1E8449" if a == r["pred_label"] else "#94A3B8" for a in ACTIVITY_NAMES]
                        ax_s.barh(ACTIVITY_NAMES, r["probs"] * 100.0, color=cols)
                        ax_s.set_xlim(0, 105); ax_s.invert_yaxis()
                        ax_s.set_xlabel("Probabilitas (%)"); ax_s.set_title(f"Probabilitas 6 Kelas — {r['short']}", fontweight="bold")
                        ax_s.grid(axis="x", linestyle="--", alpha=0.4)
                        plt.tight_layout(); st.pyplot(fig_single); plt.close(fig_single)

                    elif len(valid_res) > 1:
                        rows_cmp = []
                        for r in valid_res:
                            row = {
                                "Metode": r["short"],
                                "Fitur": r["features"],
                                "Prediksi": r["pred_label"],
                                "Cocok": "Benar" if r["pred_label"] == actual_act else "Salah",
                                "Prob (%)": round(r["max_prob"], 2),
                                "Margin (%)": round(r["margin"], 2),
                                "Latensi (ms)": round(r["latency_ms"], 2),
                            }
                            if r["fis"]:
                                row["Act Conf (%)"] = round(r["fis"]["activity_confidence"], 2)
                                row["Keputusan FIS"] = r["fis"]["operational_decision"]
                            rows_cmp.append(row)

                        st.markdown("#### Tabel Perbandingan Antar Metode")
                        st.dataframe(pd.DataFrame(rows_cmp), width="stretch", hide_index=True)

                        fig_m, ax_m = plt.subplots(figsize=(9.5, 3.6))
                        x_pos = np.arange(len(ACTIVITY_NAMES))
                        bw = 0.78 / len(valid_res)
                        palette = ["#64748B", "#0EA5E9", "#F59E0B", "#1F4E79", "#1E8449"]
                        for idx_m, r in enumerate(valid_res):
                            off = (idx_m - (len(valid_res) - 1) / 2.0) * bw
                            ax_m.bar(x_pos + off, r["probs"] * 100.0, width=bw, label=r["short"], color=palette[idx_m % len(palette)])
                        ax_m.set_xticks(x_pos); ax_m.set_xticklabels(ACTIVITY_NAMES, rotation=15, ha="right")
                        ax_m.set_ylim(0, 108); ax_m.set_ylabel("Probabilitas (%)")
                        ax_m.set_title(f"Perbandingan Probabilitas Antar Metode (Sampel #{s_idx} — Aktual: {actual_act})", fontweight="bold")
                        ax_m.grid(axis="y", linestyle="--", alpha=0.4); ax_m.legend(fontsize=8.5)
                        plt.tight_layout(); st.pyplot(fig_m); plt.close(fig_m)

                        # Tampilkan banner FIS dari metode terakhir jika tersedia
                        fis_res = [r for r in valid_res if r["fis"] is not None]
                        if fis_res:
                            rf = fis_res[-1]
                            render_decision_banner(rf["fis"]["operational_decision"], rf["fis"]["decision_description"], title_prefix=f"Keputusan FIS ({rf['short']})")

            # --- TAB B: UPLOAD CSV ---
            with tab_csv:
                if sample_csv_path and os.path.exists(sample_csv_path):
                    with open(sample_csv_path, "rb") as f_csv:
                        st.download_button("Download Contoh CSV (5 Sampel UCI HAR, 561 Fitur)", f_csv.read(), "sample_har_test_5samples.csv", "text/csv")

                up = st.file_uploader("Upload file CSV fitur sensor (561 atau 250 fitur):", type=["csv"])
                if up is not None:
                    try:
                        X_up = pd.read_csv(up).select_dtypes(include=[np.number]).values
                        out_df = pd.DataFrame({"Sampel": np.arange(len(X_up))})
                        for m in selected_methods:
                            try:
                                b = run_batch_inference(m, X_up, models_dict, selected_indices, fis_engine, force_fis=apply_fis_all)
                                tag = b["short"]
                                out_df[f"{tag}_Pred"] = b["pred_labels"]
                                out_df[f"{tag}_Prob(%)"] = b["max_prob"]
                                if any(v is not None for v in b["act_conf"]):
                                    out_df[f"{tag}_Decision"] = b["decision"]
                            except Exception as ex_m:
                                st.warning(f"{METHOD_SPECS[m]['short']} dilewati: {ex_m}")
                        st.dataframe(out_df, width="stretch", hide_index=True)
                    except Exception as ex:
                        st.error(f"Gagal membaca CSV: {ex}")

            # --- TAB C: UJI KETAHANAN NOISE ---
            with tab_noise:
                if data_bundle is not None:
                    nc1, nc2 = st.columns(2)
                    w_idx = nc1.number_input("Indeks Sampel Uji:", 0, len(data_bundle["X_test"]) - 1, 1, 1)
                    sigma = nc2.slider("Intensitas Noise Sensor (σ):", 0.0, 1.0, 0.25, 0.05)

                    base_x = data_bundle["X_test"][int(w_idx)]
                    noisy_x = np.clip(base_x + np.random.default_rng(99).normal(0.0, sigma, size=base_x.shape), -1.0, 1.0)
                    true_lbl = ACTIVITY_NAMES[int(data_bundle["y_test"][int(w_idx)])]
                    st.caption(f"Sampel #{w_idx} | Ground Truth: **{true_lbl}** | Noise σ = `{sigma:.2f}`")

                    n_rows = []
                    for m in selected_methods:
                        rc = run_single_inference(m, base_x, models_dict, selected_indices, fis_engine, force_fis=True)
                        rn = run_single_inference(m, noisy_x, models_dict, selected_indices, fis_engine, force_fis=True)
                        if "error" in rc or "error" in rn:
                            continue
                        n_rows.append({
                            "Metode": rc["short"],
                            "Prediksi Bersih": rc["pred_label"],
                            "Prediksi Bernoise": rn["pred_label"],
                            "Prob Bersih -> Bernoise": f"{rc['max_prob']:.1f}% -> {rn['max_prob']:.1f}%",
                            "ActConf Bernoise": f"{rn['fis']['activity_confidence']:.1f}%",
                            "Keputusan FIS": rn["fis"]["operational_decision"],
                        })
                    st.dataframe(pd.DataFrame(n_rows), width="stretch", hide_index=True)
