"""
=============================================================================
TUGAS BESAR KECERDASAN BUATAN (TE2514031) - SEMESTER GASAL 2026/2027
Kelompok 13: Human Activity Recognition from Smartphone Sensors
Minggu 15: Mamdani Fuzzy Inference System (FIS) & Integrasi Model E
=============================================================================
Pipeline End-to-End (Model E):
  Raw/250 GA Features -> Model D (GA + PSO + CNN-LSTM) -> Softmax Probabilities
  + Sensor Signal Energy -> Mamdani FIS -> Activity Confidence, State Confidence
  & Operational Decision Support
=============================================================================
"""

import os
import json
import time
import shutil
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import torch
import torch.nn as nn

# ---------------------------------------------------------------------------
# 1. Konfigurasi Path & Konstanta
# ---------------------------------------------------------------------------
BASE_DIR = os.path.dirname(os.path.abspath(__file__))
WORKSPACE_ROOT = os.path.abspath(os.path.join(BASE_DIR, ".."))
PLOTS_DIR = os.path.join(BASE_DIR, "plots")
ARTIFACTS_DIR = os.path.join(BASE_DIR, "artifacts")
os.makedirs(PLOTS_DIR, exist_ok=True)
os.makedirs(ARTIFACTS_DIR, exist_ok=True)

DATA_PATH = os.path.join(WORKSPACE_ROOT, "W12_Data_Preprocessing_Baseline", "preprocessed_har_data.npz")
W12_METRICS_PATH = os.path.join(WORKSPACE_ROOT, "W12_Data_Preprocessing_Baseline", "baseline_metrics.json")
W13_GA_PATH = os.path.join(WORKSPACE_ROOT, "W13_Genetic_Algorithm", "ga_results.json")
W13_COMP_PATH = os.path.join(WORKSPACE_ROOT, "W13_Genetic_Algorithm", "model_comparison_w13.json")
W14_COMP_PATH = os.path.join(WORKSPACE_ROOT, "W14_PSO_Neural Network", "model_comparison_w14.json")
W14_PSO_PATH = os.path.join(WORKSPACE_ROOT, "W14_PSO_Neural Network", "pso_results.json")
W14_MODEL_D_PATH = os.path.join(WORKSPACE_ROOT, "W14_PSO_Neural Network", "model_d_ga_pso_cnn_lstm.pt")

LOCAL_MODEL_D_PATH = os.path.join(ARTIFACTS_DIR, "model_d_ga_pso_cnn_lstm.pt")
FUZZY_EVAL_PATH = os.path.join(BASE_DIR, "fuzzy_evaluation_w15.json")
RULES_CSV_PATH = os.path.join(BASE_DIR, "fuzzy_rules_table.csv")
SAMPLE_SUITE_PATH = os.path.join(ARTIFACTS_DIR, "sample_test_suite.npz")
SAMPLE_CSV_PATH = os.path.join(ARTIFACTS_DIR, "sample_har_test_5samples.csv")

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


# ---------------------------------------------------------------------------
# 2. Arsitektur Model D (GA + PSO + CNN-LSTM)
# ---------------------------------------------------------------------------
class ConfigurableCNNLSTM(nn.Module):
    def __init__(self, num_features, num_classes=6, cnn_filters=96, kernel_size=5, lstm_units=76, dropout_rate=0.45):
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


# ---------------------------------------------------------------------------
# 3. Fungsi Keanggotaan Fuzzy (Triangular & Trapezoidal)
# ---------------------------------------------------------------------------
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
    if kind == "trimf":
        return float(trimf(arr, params)[0])
    return float(trapmf(arr, params)[0])


def eval_mf_curve(u: np.ndarray, mf_def: tuple) -> np.ndarray:
    kind, params = mf_def
    if kind == "trimf":
        return trimf(u, params)
    return trapmf(u, params)


# ---------------------------------------------------------------------------
# 4. Sistem Inferensi Fuzzy Mamdani (FIS Layer untuk HAR)
# ---------------------------------------------------------------------------
class MamdaniHARFuzzySystem:
    """
    Fuzzy Inference System (Mamdani) untuk Decision-Support Layer HAR:
    Inputs:
      1. max_prob (0-100%): Probabilitas maksimum softmax Model D
      2. margin (0-100%): Selisih probabilitas kelas #1 dan #2 (P1 - P2)
      3. kinematic_cons (0-100%): Konsistensi energi sinyal akselerasi terhadap
         kategori kelas prediksi (Statis vs Dinamis)
    Outputs (Centroid Defuzzification):
      1. activity_confidence (0-100%): Kepercayaan label aktivitas spesifik
      2. state_confidence (0-100%): Kepercayaan kondisi mobilitas & eksekusi aksi
    """

    def __init__(self, resolution: int = 1001):
        self.u = np.linspace(0.0, 100.0, resolution)

        # Definisi Membership Functions Input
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

        # Definisi Membership Functions Output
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

        # Precompute kurva output untuk kecepatan tinggi
        self._out_act_curves = {
            k: eval_mf_curve(self.u, v) for k, v in self.output_mfs["activity_conf"].items()
        }
        self._out_state_curves = {
            k: eval_mf_curve(self.u, v) for k, v in self.output_mfs["state_conf"].items()
        }

        # Membangun Rule Base lengkap (3 x 3 x 3 = 27 aturan)
        self.rules = self._build_rule_base()

    def _build_rule_base(self):
        """
        Menghasilkan 27 aturan Mamdani yang lengkap (100% coverage, zero dead zones)
        serta terjamin monotonik terhadap kualitas probabilitas dan konsistensi kinematik.
        """
        prob_levels = ["Low", "Medium", "High"]
        margin_levels = ["Ambiguous", "Moderate", "Distinct"]
        kin_levels = ["Conflict", "Transitional", "Consistent"]

        # Lookup pemetaan deterministik berbasis prinsip rekayasa keputusan
        rules = []
        rule_id = 1
        for p in prob_levels:
            for m in margin_levels:
                for k in kin_levels:
                    # Penentuan Activity Confidence
                    if k == "Conflict":
                        if p == "High" and m == "Distinct":
                            act_out = "Low_Review"
                            state_out = "Hold_Anomaly"
                            rationale = "Anomali: Probabilitas NN tinggi namun energi sensor kontradiktif."
                        elif p in ("High", "Medium") and m in ("Moderate", "Distinct"):
                            act_out = "Uncertain"
                            state_out = "Hold_Anomaly"
                            rationale = "Konflik kinematik melemahkan validitas prediksi moderat."
                        else:
                            act_out = "Uncertain"
                            state_out = "Hold_Anomaly"
                            rationale = "Probabilitas rendah dan sinyal sensor bertentangan."
                    elif k == "Transitional":
                        if p == "High" and m == "Distinct":
                            act_out = "Reliable"
                            state_out = "Monitor"
                            rationale = "Prediksi tegas pada zona energi transisi antar aktivitas."
                        elif p == "High" and m == "Moderate":
                            act_out = "Reliable"
                            state_out = "Monitor"
                            rationale = "Probabilitas tinggi dengan margin cukup di zona transisi."
                        elif p == "Medium" and m in ("Moderate", "Distinct"):
                            act_out = "Low_Review"
                            state_out = "Monitor"
                            rationale = "Keyakinan sedang pada zona transisi; perlu pantauan."
                        elif p in ("High", "Medium") and m == "Ambiguous":
                            act_out = "Low_Review"
                            state_out = "Monitor"
                            rationale = "Dua kelas bersaing ketat saat fase transisi gerak."
                        else:
                            act_out = "Uncertain"
                            state_out = "Hold_Anomaly"
                            rationale = "Probabilitas rendah di fase transisi tidak stabil."
                    else:  # k == "Consistent"
                        if p == "High" and m == "Distinct":
                            act_out = "High_Trust"
                            state_out = "Stable"
                            rationale = "Optimal: Probabilitas tinggi, margin tegas, dan fisik konsisten."
                        elif p == "High" and m == "Moderate":
                            act_out = "Reliable"
                            state_out = "Stable"
                            rationale = "Andal: Probabilitas tinggi dan energi fisik sesuai."
                        elif p == "High" and m == "Ambiguous":
                            act_out = "Low_Review"
                            state_out = "Monitor"
                            rationale = "Energi sesuai namun ada dua kandidat kelas berdekatan."
                        elif p == "Medium" and m == "Distinct":
                            act_out = "Reliable"
                            state_out = "Stable"
                            rationale = "Cukup andal: Margin antar kelas jelas dan fisik konsisten."
                        elif p == "Medium" and m == "Moderate":
                            act_out = "Reliable"
                            state_out = "Monitor"
                            rationale = "Prediksi wajar dengan keyakinan moderat yang konsisten."
                        elif p == "Medium" and m == "Ambiguous":
                            act_out = "Low_Review"
                            state_out = "Monitor"
                            rationale = "Ambiguitas kelas mirip (mis. Sitting vs Standing)."
                        elif p == "Low" and m == "Distinct":
                            act_out = "Low_Review"
                            state_out = "Monitor"
                            rationale = "Distribusi probabilitas menyebar meski fisik konsisten."
                        else:
                            act_out = "Uncertain"
                            state_out = "Hold_Anomaly"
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
    def compute_signal_energy_from_features(x_vec: np.ndarray, selected_indices=None) -> float:
        """
        Menghitung intensitas energi sinyal akselerasi dinamis (0-100%)
        dari fitur tBodyAccMag-std() (idx 201) dan fBodyAccMag-mean() (idx 502).
        Mendukung vektor 561 fitur penuh maupun vektor 250 fitur hasil GA.
        """
        x_arr = np.asarray(x_vec, dtype=float).ravel()
        if x_arr.shape[0] == 561:
            v1 = x_arr[IDX_BODY_ACC_MAG_STD]
            v2 = x_arr[IDX_FREQ_ACC_MAG_MEAN]
        elif selected_indices is not None and x_arr.shape[0] == len(selected_indices):
            pos1 = selected_indices.index(IDX_BODY_ACC_MAG_STD)
            pos2 = selected_indices.index(IDX_FREQ_ACC_MAG_MEAN)
            v1 = x_arr[pos1]
            v2 = x_arr[pos2]
        else:
            # Fallback generik bila dimensi kustom: gunakan RMS fitur terstandarisasi
            rms = float(np.sqrt(np.mean(x_arr ** 2)))
            return float(np.clip(rms * 100.0, 0.0, 100.0))

        raw_avg = 0.5 * (v1 + v2)
        return float(np.clip((raw_avg + 1.0) / 2.0 * 100.0, 0.0, 100.0))

    @staticmethod
    def compute_kinematic_consistency(pred_class_idx: int, signal_energy: float) -> float:
        """
        Mengukur keselarasan fisik (0-100%) antara prediksi kelas (Statis vs Dinamis)
        dan besarnya energi sinyal akselerasi terukur.
        """
        if pred_class_idx in STATIC_CLASS_IDS:
            # Aktivitas statis seharusnya berenergi rendah (<= 8% -> 100%, >= 38% -> 0%)
            cons = 100.0 * np.clip(1.0 - (signal_energy - 8.0) / 30.0, 0.0, 1.0)
        else:
            # Aktivitas dinamis seharusnya memiliki energi gerak (>= 28% -> 100%, <= 5% -> 0%)
            cons = 100.0 * np.clip((signal_energy - 5.0) / 23.0, 0.0, 1.0)
        return float(cons)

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
        """
        Menjalankan inferensi Mamdani penuh: Fuzzifikasi -> Evaluasi 27 Aturan (MIN)
        -> Agregasi (MAX) -> Defuzzifikasi Centroid (CoA).
        """
        max_prob = float(np.clip(max_prob, 0.0, 100.0))
        margin = float(np.clip(margin, 0.0, 100.0))
        kinematic_cons = float(np.clip(kinematic_cons, 0.0, 100.0))

        # 1. Fuzzifikasi
        mu_p = {k: eval_mf(max_prob, v) for k, v in self.input_mfs["max_prob"].items()}
        mu_m = {k: eval_mf(margin, v) for k, v in self.input_mfs["margin"].items()}
        mu_k = {k: eval_mf(kinematic_cons, v) for k, v in self.input_mfs["kinematic_cons"].items()}

        # 2 & 3. Rule Firing (MIN) & Aggregation (MAX)
        agg_act = np.zeros_like(self.u)
        agg_state = np.zeros_like(self.u)
        fired_rules = []

        for rule in self.rules:
            alpha = min(mu_p[rule["max_prob"]], mu_m[rule["margin"]], mu_k[rule["kinematic_cons"]])
            if alpha > 1e-6:
                act_clip = np.minimum(alpha, self._out_act_curves[rule["activity_conf"]])
                state_clip = np.minimum(alpha, self._out_state_curves[rule["state_conf"]])
                agg_act = np.maximum(agg_act, act_clip)
                agg_state = np.maximum(agg_state, state_clip)
                if return_details:
                    fired_rules.append({
                        "rule_id": rule["rule_id"],
                        "alpha": round(float(alpha), 4),
                        "antecedent": f"P={rule['max_prob']} & Margin={rule['margin']} & Kin={rule['kinematic_cons']}",
                        "consequent": f"Act={rule['activity_conf']} | State={rule['state_conf']}",
                        "rationale": rule["rationale"],
                    })

        # 4. Defuzzifikasi Centroid
        sum_act = float(np.sum(agg_act))
        sum_state = float(np.sum(agg_state))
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
# 5. Model E End-to-End Pipeline (Model D + Mamdani FIS)
# ---------------------------------------------------------------------------
class ModelEHybridPipeline:
    def __init__(self, model_path: str, selected_indices: list):
        self.device = torch.device("cpu")
        self.selected_indices = list(selected_indices)
        ckpt = torch.load(model_path, map_location=self.device, weights_only=False)
        cfg = ckpt["config"]
        self.config = cfg
        self.activity_names = ckpt.get("activity_names", ACTIVITY_NAMES)
        self.model = ConfigurableCNNLSTM(
            num_features=ckpt["num_features"],
            num_classes=ckpt["num_classes"],
            cnn_filters=cfg["cnn_filters"],
            kernel_size=cfg["kernel_size"],
            lstm_units=cfg["lstm_units"],
            dropout_rate=cfg["dropout_rate"],
        ).to(self.device)
        self.model.load_state_dict(ckpt["model_state_dict"])
        self.model.eval()
        self.fis = MamdaniHARFuzzySystem()

    def predict_batch(self, X_input: np.ndarray) -> dict:
        X_arr = np.asarray(X_input, dtype=np.float32)
        if X_arr.ndim == 1:
            X_arr = X_arr.reshape(1, -1)

        if X_arr.shape[1] == 561:
            X_ga = X_arr[:, self.selected_indices]
        elif X_arr.shape[1] == len(self.selected_indices):
            X_ga = X_arr
        else:
            raise ValueError(
                f"Dimensi fitur input ({X_arr.shape[1]}) harus 561 (full UCI HAR) atau {len(self.selected_indices)} (GA selected)."
            )

        # Inference Model D (batched untuk efisiensi)
        probs_list = []
        batch_size = 256
        with torch.no_grad():
            for i in range(0, len(X_ga), batch_size):
                bx = torch.tensor(X_ga[i : i + batch_size], dtype=torch.float32)
                logits = self.model(bx)
                probs_list.append(torch.softmax(logits, dim=1).numpy())
        probs = np.vstack(probs_list)

        preds = np.argmax(probs, axis=1)
        sorted_p = np.sort(probs, axis=1)
        max_probs = sorted_p[:, -1] * 100.0
        margins = (sorted_p[:, -1] - sorted_p[:, -2]) * 100.0

        energies = []
        kin_cons_list = []
        act_confs = []
        state_confs = []
        decisions = []

        for idx in range(len(X_arr)):
            e = self.fis.compute_signal_energy_from_features(X_arr[idx], self.selected_indices)
            kc = self.fis.compute_kinematic_consistency(int(preds[idx]), e)
            fis_out = self.fis.infer(max_probs[idx], margins[idx], kc, return_details=False)
            energies.append(e)
            kin_cons_list.append(kc)
            act_confs.append(fis_out["activity_confidence"])
            state_confs.append(fis_out["state_confidence"])
            decisions.append(fis_out["operational_decision"])

        return {
            "probs": probs,
            "pred_indices": preds,
            "pred_labels": [self.activity_names[int(i)] for i in preds],
            "max_prob": max_probs,
            "margin": margins,
            "signal_energy": np.array(energies),
            "kinematic_consistency": np.array(kin_cons_list),
            "activity_confidence": np.array(act_confs),
            "state_confidence": np.array(state_confs),
            "operational_decision": decisions,
        }

    def predict_single_detailed(self, x_vec: np.ndarray) -> dict:
        x_arr = np.asarray(x_vec, dtype=np.float32).ravel()
        res = self.predict_batch(x_arr.reshape(1, -1))
        fis_detail = self.fis.infer(
            float(res["max_prob"][0]),
            float(res["margin"][0]),
            float(res["kinematic_consistency"][0]),
            return_details=True,
        )
        pred_idx = int(res["pred_indices"][0])
        pred_state_cat = "DINAMIS (Active Motion)" if pred_idx in DYNAMIC_CLASS_IDS else "STATIS (Postural)"
        return {
            "predicted_class_idx": pred_idx,
            "predicted_activity": res["pred_labels"][0],
            "predicted_macro_state": pred_state_cat,
            "probabilities": {self.activity_names[i]: float(res["probs"][0, i]) for i in range(6)},
            "max_prob": float(res["max_prob"][0]),
            "margin": float(res["margin"][0]),
            "signal_energy": float(res["signal_energy"][0]),
            "kinematic_consistency": float(res["kinematic_consistency"][0]),
            "fis_detail": fis_detail,
        }


# ---------------------------------------------------------------------------
# 6. Quality Assurance: Uji Konsistensi Rule & Skenario Ekstrem
# ---------------------------------------------------------------------------
def run_quality_assurance(fis: MamdaniHARFuzzySystem):
    print("\n🔍 Menjalankan Quality Assurance (Rule Consistency & Extreme Scenarios)...")

    # A. Rule Coverage Check pada grid 11 x 11 x 11 = 1.331 titik
    grid_vals = np.linspace(0.0, 100.0, 11)
    zero_fire_points = 0
    for p in grid_vals:
        for m in grid_vals:
            for k in grid_vals:
                mu_p = max(eval_mf(p, v) for v in fis.input_mfs["max_prob"].values())
                mu_m = max(eval_mf(m, v) for v in fis.input_mfs["margin"].values())
                mu_k = max(eval_mf(k, v) for v in fis.input_mfs["kinematic_cons"].values())
                if min(mu_p, mu_m, mu_k) <= 1e-6:
                    zero_fire_points += 1

    # B. Monotonicity Check: Naiknya Max_Probability (dengan margin=70, kin=90 tetap)
    prob_sweep = np.linspace(20.0, 99.0, 17)
    act_sweep = [fis.infer(p, 70.0, 90.0)["activity_confidence"] for p in prob_sweep]
    monotone_violations = sum(1 for i in range(len(act_sweep) - 1) if act_sweep[i + 1] < act_sweep[i] - 0.5)

    # C. 5 Skenario Ekstrem & Edge-Case
    extreme_scenarios = [
        {
            "scenario_id": "S1_Perfect_Dynamic",
            "description": "Prediksi WALKING sangat yakin & energi gerak tinggi konsisten",
            "max_prob": 98.0,
            "margin": 95.0,
            "kinematic_cons": 98.0,
        },
        {
            "scenario_id": "S2_Perfect_Static",
            "description": "Prediksi LAYING yakin & sensor diam total (energi rendah)",
            "max_prob": 96.0,
            "margin": 92.0,
            "kinematic_cons": 100.0,
        },
        {
            "scenario_id": "S3_Ambiguous_Posture",
            "description": "Ambiguitas SITTING vs STANDING (P1=52%, P2=46%, Margin=6%)",
            "max_prob": 52.0,
            "margin": 6.0,
            "kinematic_cons": 92.0,
        },
        {
            "scenario_id": "S4_Kinematic_Conflict",
            "description": "Anomali: Model D yakin 94% SITTING tetapi akselerasi sangat tinggi (Konflik 5%)",
            "max_prob": 94.0,
            "margin": 88.0,
            "kinematic_cons": 5.0,
        },
        {
            "scenario_id": "S5_Total_Noise_Uncertainty",
            "description": "Sinyal korup/acak: probabilitas menyebar merata (Pmax=22%, Margin=3%, Kin=15%)",
            "max_prob": 22.0,
            "margin": 3.0,
            "kinematic_cons": 15.0,
        },
    ]

    scenario_results = []
    for sc in extreme_scenarios:
        res = fis.infer(sc["max_prob"], sc["margin"], sc["kinematic_cons"], return_details=True)
        scenario_results.append({
            **sc,
            "activity_confidence": round(res["activity_confidence"], 2),
            "state_confidence": round(res["state_confidence"], 2),
            "operational_decision": res["operational_decision"],
            "top_rule": res["fired_rules"][0]["rule_id"] if res["fired_rules"] else "-",
        })
        print(
            f"   • {sc['scenario_id']:26s} -> ActConf={res['activity_confidence']:5.1f}% | "
            f"StateConf={res['state_confidence']:5.1f}% | Decision={res['operational_decision']}"
        )

    qa_report = {
        "total_rules": len(fis.rules),
        "grid_points_tested": int(len(grid_vals) ** 3),
        "zero_fire_points": int(zero_fire_points),
        "coverage_pct": 100.0 * (1.0 - zero_fire_points / (len(grid_vals) ** 3)),
        "monotonicity_violations": int(monotone_violations),
        "extreme_scenarios": scenario_results,
    }
    print(f"   ✅ Grid Coverage: {qa_report['coverage_pct']:.2f}% | Monotonicity Violations: {monotone_violations}")
    return qa_report


# ---------------------------------------------------------------------------
# 7. Pembuatan Plot Resolusi Tinggi untuk Laporan & Dashboard
# ---------------------------------------------------------------------------
def generate_w15_plots(fis: MamdaniHARFuzzySystem, eval_df: pd.DataFrame, model_metrics: dict):
    u = fis.u

    # Plot 1: Fungsi Keanggotaan Input & Output (5 Panel)
    fig, axes = plt.subplots(2, 3, figsize=(15, 8))
    axes = axes.flatten()

    plot_specs = [
        ("Input 1: Max Probability (%)", fis.input_mfs["max_prob"], ["#C0392B", "#E67E22", "#1E8449"]),
        ("Input 2: Probability Margin (%)", fis.input_mfs["margin"], ["#C0392B", "#D68910", "#1F618D"]),
        ("Input 3: Kinematic Consistency (%)", fis.input_mfs["kinematic_cons"], ["#922B21", "#B7950B", "#117864"]),
        ("Output 1: Activity Confidence (%)", fis.output_mfs["activity_conf"], ["#922B21", "#E67E22", "#2980B9", "#1E8449"]),
        ("Output 2: State Confidence (%)", fis.output_mfs["state_conf"], ["#922B21", "#D68910", "#1F4E79"]),
    ]

    for ax, (title, mf_dict, cols) in zip(axes[:5], plot_specs):
        for (name, mf_def), col in zip(mf_dict.items(), cols):
            y = eval_mf_curve(u, mf_def)
            ax.plot(u, y, linewidth=2.2, label=name, color=col)
            ax.fill_between(u, 0, y, alpha=0.12, color=col)
        ax.set_title(title, fontsize=11, fontweight="bold")
        ax.set_xlabel("Nilai (%)", fontsize=9)
        ax.set_ylabel("Derajat Keanggotaan (μ)", fontsize=9)
        ax.set_ylim(-0.05, 1.1)
        ax.grid(True, linestyle="--", alpha=0.5)
        ax.legend(loc="best", fontsize=8.5)

    # Panel ke-6: Ringkasan Arsitektur Model E
    axes[5].axis("off")
    summary_txt = (
        "SPESIFIKASI MAMDANI FIS (MODEL E)\n"
        "───────────────────────────────────\n"
        "• Metode Implikasi  : Mamdani MIN\n"
        "• Metode Agregasi   : MAX\n"
        "• Defuzzifikasi     : Centroid (CoA)\n"
        "• Jumlah Aturan     : 27 Aturan Lengkap\n"
        "• Cakupan Ruang     : 100.0% (0 Dead-Zone)\n"
        "• Output Keputusan  :\n"
        "  1. AUTO-EXECUTE\n"
        "  2. ACCEPT WITH MONITORING\n"
        "  3. VERIFY / RE-CHECK\n"
        "  4. HOLD / RE-SAMPLE"
    )
    axes[5].text(
        0.05, 0.5, summary_txt, fontsize=10, family="monospace",
        verticalalignment="center", bbox=dict(boxstyle="round,pad=0.6", facecolor="#F0F4F8", edgecolor="#003366")
    )

    plt.suptitle("Fungsi Keanggotaan Mamdani Fuzzy Inference System (Model E)", fontsize=13, fontweight="bold")
    plt.tight_layout()
    plt.savefig(os.path.join(PLOTS_DIR, "fis_membership_functions.png"), dpi=300)
    plt.close()

    # Plot 2: Control Surface Heatmap (Max Probability vs Margin -> Activity Confidence)
    p_grid = np.linspace(20, 100, 25)
    m_grid = np.linspace(0, 100, 25)
    z_consistent = np.zeros((len(m_grid), len(p_grid)))
    z_conflict = np.zeros((len(m_grid), len(p_grid)))

    for i, mv in enumerate(m_grid):
        for j, pv in enumerate(p_grid):
            z_consistent[i, j] = fis.infer(pv, mv, 92.0)["activity_confidence"]
            z_conflict[i, j] = fis.infer(pv, mv, 10.0)["activity_confidence"]

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(13, 5))
    im1 = ax1.imshow(
        z_consistent, origin="lower", aspect="auto", cmap="YlGnBu",
        extent=[p_grid[0], p_grid[-1], m_grid[0], m_grid[-1]], vmin=0, vmax=100
    )
    ax1.set_title("Control Surface (Kinematic = Consistent 92%)", fontsize=11, fontweight="bold")
    ax1.set_xlabel("Max Probability Model D (%)")
    ax1.set_ylabel("Probability Margin (%)")
    fig.colorbar(im1, ax=ax1, label="Activity Confidence (%)")

    im2 = ax2.imshow(
        z_conflict, origin="lower", aspect="auto", cmap="OrRd_r",
        extent=[p_grid[0], p_grid[-1], m_grid[0], m_grid[-1]], vmin=0, vmax=100
    )
    ax2.set_title("Control Surface (Kinematic = Conflict 10%)", fontsize=11, fontweight="bold")
    ax2.set_xlabel("Max Probability Model D (%)")
    ax2.set_ylabel("Probability Margin (%)")
    fig.colorbar(im2, ax=ax2, label="Activity Confidence (%)")

    plt.suptitle("Permukaan Kontrol Inferensi Mamdani (Activity Confidence Output)", fontsize=13, fontweight="bold")
    plt.tight_layout()
    plt.savefig(os.path.join(PLOTS_DIR, "fis_control_surface.png"), dpi=300)
    plt.close()

    # Plot 3: Validasi Pemisahan Confidence (Correct vs Misclassified pada Test Set)
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(13, 5))
    correct_conf = eval_df[eval_df["is_correct"] == True]["activity_confidence"]
    wrong_conf = eval_df[eval_df["is_correct"] == False]["activity_confidence"]

    ax1.hist(correct_conf, bins=20, alpha=0.72, color="#1E8449", density=True, label=f"Prediksi Benar (n={len(correct_conf)})")
    ax1.hist(wrong_conf, bins=20, alpha=0.72, color="#C0392B", density=True, label=f"Prediksi Salah (n={len(wrong_conf)})")
    ax1.axvline(correct_conf.mean(), color="#145A32", linestyle="--", linewidth=1.8, label=f"Mean Benar: {correct_conf.mean():.1f}%")
    ax1.axvline(wrong_conf.mean(), color="#78281F", linestyle="--", linewidth=1.8, label=f"Mean Salah: {wrong_conf.mean():.1f}%")
    ax1.set_title("Distribusi Fuzzy Activity Confidence: Benar vs Salah", fontsize=11, fontweight="bold")
    ax1.set_xlabel("Fuzzy Activity Confidence (%)")
    ax1.set_ylabel("Densitas")
    ax1.grid(True, linestyle="--", alpha=0.5)
    ax1.legend(fontsize=8.5)

    # Bar chart akurasi riil Model D pada setiap tier keputusan Fuzzy
    tier_order = ["AUTO-EXECUTE", "ACCEPT WITH MONITORING", "VERIFY / RE-CHECK", "HOLD / RE-SAMPLE"]
    tier_accs = []
    tier_counts = []
    for t in tier_order:
        sub = eval_df[eval_df["operational_decision"] == t]
        tier_counts.append(len(sub))
        tier_accs.append(sub["is_correct"].mean() * 100.0 if len(sub) > 0 else 0.0)

    bar_cols = ["#1E8449", "#2980B9", "#E67E22", "#C0392B"]
    bars = ax2.bar(range(len(tier_order)), tier_accs, color=bar_cols, width=0.58)
    ax2.set_xticks(range(len(tier_order)))
    ax2.set_xticklabels(["AUTO-\nEXECUTE", "ACCEPT &\nMONITOR", "VERIFY /\nRE-CHECK", "HOLD /\nRE-SAMPLE"], fontsize=9, fontweight="bold")
    ax2.set_ylim(0, 108)
    ax2.set_ylabel("Akurasi Empiris Model D di Tier (%)")
    ax2.set_title("Kalibrasi Tier Keputusan Fuzzy terhadap Akurasi Riil", fontsize=11, fontweight="bold")
    ax2.grid(axis="y", linestyle="--", alpha=0.5)
    for b, acc, cnt in zip(bars, tier_accs, tier_counts):
        ax2.text(b.get_x() + b.get_width() / 2.0, acc + 1.8, f"{acc:.1f}%\n(n={cnt})", ha="center", va="bottom", fontsize=8.5, fontweight="bold")

    plt.tight_layout()
    plt.savefig(os.path.join(PLOTS_DIR, "fis_confidence_separation.png"), dpi=300)
    plt.close()

    # Plot 4: Komparasi Lengkap Pipeline 5 Tahap (A -> B -> C -> D -> E)
    fig, ax = plt.subplots(figsize=(10, 4.8))
    labels = ["Model A\n(Baseline)", "Model B\n(GA+NN)", "Model C\n(PSO+NN)", "Model D\n(GA+PSO+NN)", "Model E\n(Model D+FIS\nAuto-Execute)"]
    vals = [
        model_metrics["model_a"]["accuracy"] * 100,
        model_metrics["model_b"]["accuracy"] * 100,
        model_metrics["model_c"]["accuracy"] * 100,
        model_metrics["model_d"]["accuracy"] * 100,
        tier_accs[0],
    ]
    colors = ["#4A6FA5", "#6C8EAD", "#2E86AB", "#1F4E79", "#1E8449"]
    bars = ax.bar(labels, vals, color=colors, width=0.55)
    ax.set_ylim(70, 103)
    ax.set_ylabel("Akurasi / Reliabilitas Prediksi (%)", fontsize=10)
    ax.set_title("Evolusi Performa Sistem Hibrida (Minggu 12 s.d. Minggu 15)", fontsize=12, fontweight="bold")
    ax.grid(axis="y", linestyle="--", alpha=0.5)
    for b, v in zip(bars, vals):
        ax.text(b.get_x() + b.get_width() / 2.0, v + 0.6, f"{v:.2f}%", ha="center", va="bottom", fontsize=9.5, fontweight="bold")
    plt.tight_layout()
    plt.savefig(os.path.join(PLOTS_DIR, "hybrid_system_progression.png"), dpi=300)
    plt.close()
    print(f"[INFO] 4 visualisasi resolusi tinggi disimpan di: {PLOTS_DIR}")


# ---------------------------------------------------------------------------
# 8. Eksekusi Utama: Evaluasi Model E, Bundling Artefak & Export Laporan JSON
# ---------------------------------------------------------------------------
def main():
    print("=" * 72)
    print(" MINGGU 15: MAMDANI FUZZY INFERENCE SYSTEM & INTEGRASI MODEL E")
    print("=" * 72)

    # 1. Salin artefak ringan agar W15_Fuzzy_Deployment mandiri untuk Streamlit Cloud
    shutil.copy2(W14_MODEL_D_PATH, LOCAL_MODEL_D_PATH)
    shutil.copy2(W14_COMP_PATH, os.path.join(ARTIFACTS_DIR, "model_comparison_w14.json"))
    shutil.copy2(W14_PSO_PATH, os.path.join(ARTIFACTS_DIR, "pso_results.json"))
    shutil.copy2(W13_GA_PATH, os.path.join(ARTIFACTS_DIR, "ga_results.json"))
    shutil.copy2(W12_METRICS_PATH, os.path.join(ARTIFACTS_DIR, "baseline_metrics.json"))

    with open(W14_COMP_PATH, "r") as f:
        comp_w14 = json.load(f)
    selected_indices = comp_w14["selected_indices"]

    # 2. Load Isolated Test Set dari W12 (9 Subjek, 2.947 sampel)
    npz = np.load(DATA_PATH, allow_pickle=True)
    X_test = npz["X_test"]
    y_test = npz["y_test"] - 1
    feature_names = [str(f) for f in npz["feature_names"]]

    # Buat paket sampel uji ringan (120 sampel terstratifikasi: 20 per kelas) untuk Cloud Deployment
    rng = np.random.default_rng(42)
    sample_idxs = []
    for c in range(6):
        c_idxs = np.where(y_test == c)[0]
        chosen = rng.choice(c_idxs, size=min(20, len(c_idxs)), replace=False)
        sample_idxs.extend(chosen.tolist())
    sample_idxs = sorted(sample_idxs)
    np.savez_compressed(
        SAMPLE_SUITE_PATH,
        X_sample=X_test[sample_idxs].astype(np.float32),
        y_sample=(y_test[sample_idxs] + 1).astype(np.int64),
        activity_names=npz["activity_names"],
        feature_names=npz["feature_names"],
        class_counts_train=np.bincount(npz["y_train"] - 1),
        class_counts_val=np.bincount(npz["y_val"] - 1),
        class_counts_test=np.bincount(y_test),
    )

    # Buat file contoh CSV 5 sampel (561 fitur + kolom actual_label opsional tidak dimasukkan agar langsung siap upload)
    demo_5_idxs = [int(np.where(y_test == c)[0][0]) for c in range(5)]
    pd.DataFrame(X_test[demo_5_idxs], columns=feature_names).to_csv(SAMPLE_CSV_PATH, index=False)

    # 3. Jalankan Pipeline Model E pada seluruh 2.947 sampel Test Set
    t0 = time.time()
    pipeline = ModelEHybridPipeline(LOCAL_MODEL_D_PATH, selected_indices)
    res = pipeline.predict_batch(X_test)
    elapsed = time.time() - t0

    df_eval = pd.DataFrame({
        "true_label": [ACTIVITY_NAMES[i] for i in y_test],
        "pred_label": res["pred_labels"],
        "is_correct": res["pred_indices"] == y_test,
        "max_prob": res["max_prob"],
        "margin": res["margin"],
        "signal_energy": res["signal_energy"],
        "kinematic_consistency": res["kinematic_consistency"],
        "activity_confidence": res["activity_confidence"],
        "state_confidence": res["state_confidence"],
        "operational_decision": res["operational_decision"],
    })

    # Simpan Rule Table ke CSV
    pd.DataFrame(pipeline.fis.rules).to_csv(RULES_CSV_PATH, index=False)

    # 4. Jalankan Quality Assurance (Coverage, Monotonicity & 5 Extreme Scenarios)
    qa_report = run_quality_assurance(pipeline.fis)

    # 5. Rekapitulasi Statistik Evaluasi Model E
    tier_summary = []
    for t in ["AUTO-EXECUTE", "ACCEPT WITH MONITORING", "VERIFY / RE-CHECK", "HOLD / RE-SAMPLE"]:
        sub = df_eval[df_eval["operational_decision"] == t]
        tier_summary.append({
            "decision_tier": t,
            "count": int(len(sub)),
            "pct_of_test": round(100.0 * len(sub) / len(df_eval), 2),
            "empirical_model_d_accuracy_pct": round(float(sub["is_correct"].mean() * 100.0), 2) if len(sub) > 0 else 0.0,
            "mean_activity_confidence": round(float(sub["activity_confidence"].mean()), 2) if len(sub) > 0 else 0.0,
            "mean_state_confidence": round(float(sub["state_confidence"].mean()), 2) if len(sub) > 0 else 0.0,
        })

    # Contoh inferensi end-to-end detail (1 kasus yakin benar & 1 kasus ambigu/konflik)
    correct_hi = df_eval[(df_eval["is_correct"]) & (df_eval["operational_decision"] == "AUTO-EXECUTE")].index[0]
    ambig_cases = df_eval[df_eval["operational_decision"].isin(["VERIFY / RE-CHECK", "HOLD / RE-SAMPLE"])]
    ambig_idx = int(ambig_cases.index[0]) if len(ambig_cases) > 0 else int(df_eval.index[10])

    ex_clear = pipeline.predict_single_detailed(X_test[int(correct_hi)])
    ex_clear["actual_label"] = ACTIVITY_NAMES[int(y_test[int(correct_hi)])]
    ex_clear["sample_index"] = int(correct_hi)
    ex_clear["fis_detail"].pop("agg_act_curve", None)
    ex_clear["fis_detail"].pop("agg_state_curve", None)

    ex_ambig = pipeline.predict_single_detailed(X_test[ambig_idx])
    ex_ambig["actual_label"] = ACTIVITY_NAMES[int(y_test[ambig_idx])]
    ex_ambig["sample_index"] = int(ambig_idx)
    ex_ambig["fis_detail"].pop("agg_act_curve", None)
    ex_ambig["fis_detail"].pop("agg_state_curve", None)

    correct_mask = df_eval["is_correct"] == True
    eval_summary = {
        "model_e_overview": {
            "base_predictor": "Model D (GA 250 Features + PSO Tuned CNN-LSTM)",
            "fuzzy_method": "Mamdani FIS (MIN-MAX Implication, Centroid Defuzzification)",
            "test_samples": int(len(df_eval)),
            "model_d_test_accuracy_pct": round(float(df_eval["is_correct"].mean() * 100.0), 2),
            "inference_time_total_sec": round(float(elapsed), 3),
            "latency_per_sample_ms": round(float(elapsed * 1000.0 / len(df_eval)), 3),
        },
        "confidence_separation": {
            "correct_predictions_count": int(correct_mask.sum()),
            "correct_mean_act_conf": round(float(df_eval.loc[correct_mask, "activity_confidence"].mean()), 2),
            "correct_mean_state_conf": round(float(df_eval.loc[correct_mask, "state_confidence"].mean()), 2),
            "incorrect_predictions_count": int((~correct_mask).sum()),
            "incorrect_mean_act_conf": round(float(df_eval.loc[~correct_mask, "activity_confidence"].mean()), 2),
            "incorrect_mean_state_conf": round(float(df_eval.loc[~correct_mask, "state_confidence"].mean()), 2),
        },
        "decision_tier_breakdown": tier_summary,
        "quality_assurance": qa_report,
        "end_to_end_examples": {
            "high_confidence_case": ex_clear,
            "uncertain_or_ambiguous_case": ex_ambig,
        },
    }

    with open(FUZZY_EVAL_PATH, "w") as f:
        json.dump(eval_summary, f, indent=4)

    # 6. Generate 4 Plot Visualisasi
    generate_w15_plots(pipeline.fis, df_eval, comp_w14)

    print("\n" + "=" * 72)
    print(" RINGKASAN EVALUASI MODEL E (MODEL D + MAMDANI FIS)")
    print("=" * 72)
    print(f" • Total Sampel Test      : {len(df_eval)} sampel | Waktu Total: {elapsed:.2f}s ({elapsed*1000/len(df_eval):.2f} ms/sampel)")
    print(f" • Mean Confidence (Benar): {eval_summary['confidence_separation']['correct_mean_act_conf']:.2f}%")
    print(f" • Mean Confidence (Salah): {eval_summary['confidence_separation']['incorrect_mean_act_conf']:.2f}%")
    for t in tier_summary:
        print(
            f"   - {t['decision_tier']:23s}: {t['count']:4d} sampel ({t['pct_of_test']:5.2f}%) "
            f"| Akurasi Riil: {t['empirical_model_d_accuracy_pct']:5.2f}%"
        )
    print("=" * 72)
    print(f"[SUKSES] Hasil evaluasi disimpan di: {FUZZY_EVAL_PATH}")


if __name__ == "__main__":
    main()
