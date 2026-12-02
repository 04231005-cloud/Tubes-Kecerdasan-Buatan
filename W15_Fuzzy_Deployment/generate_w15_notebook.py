import json
import os


def create_w15_notebook(output_path, artifacts_dir):
    with open(os.path.join(artifacts_dir, "model_comparison_w14.json"), "r") as f:
        comp_w14 = json.load(f)
    selected_indices = comp_w14["selected_indices"]

    cells = []

    def add_md(source):
        cells.append({
            "cell_type": "markdown",
            "metadata": {},
            "source": [line + "\n" for line in source.strip().split("\n")],
        })

    def add_code(source):
        cells.append({
            "cell_type": "code",
            "execution_count": None,
            "metadata": {},
            "outputs": [],
            "source": [line + "\n" for line in source.strip().split("\n")],
        })

    add_md("""# Tugas Besar Kecerdasan Buatan (TE2514031) - Kelompok 13
## Milestone Minggu 15: Mamdani Fuzzy Inference System (FIS) & Integrasi Model E

* **Topik**: Human Activity Recognition from Smartphone Sensors (UCI ID 240)
* **Dosen Pengampu**: Ir. Muhammad Ridho Dewanto, S.T., M.T.
* **Institusi**: Institut Teknologi Kalimantan (ITK)
* **Anggota Kelompok 13**:
  1. Muhammad Haekal (*Data Engineer & Pipeline Lead*)
  2. Ali Rizqi Nurpebrianto (*GA Optimization Specialist*)
  3. Teodoro Junior Canoy (*Deep Learning & PSO Lead*)
  4. Zuda Ersa Hidayat (*Fuzzy Logic & Deployment Lead*)

---
### Fokus Pengerjaan Minggu 15:
1. Merancang **Mamdani Fuzzy Inference System (FIS)** sebagai *Decision-Support Layer* dengan 3 variabel input (`Max_Probability`, `Probability_Margin`, `Kinematic_Consistency`) dan 2 variabel output (`Activity_Confidence`, `State_Confidence`).
2. Menyusun **27 aturan Mamdani lengkap** (*100% Rule Space Coverage*, metode implikasi `MIN`, agregasi `MAX`, dan defuzzifikasi `Centroid / CoA`).
3. Menghubungkan output probabilistik **Model D (GA + PSO + CNN-LSTM)** dan energi sinyal sensor ke modul FIS membentuk **Model E (End-to-End Hybrid System)**.
4. Melakukan **Quality Assurance**: uji cakupan aturan, uji monotonisitas, uji 5 skenario ekstrem, dan evaluasi pemisahan keyakinan prediksi pada *Isolated Test Set* (2.947 sampel).""")

    # Langkah 1: Setup & Unduh Dataset UCI HAR
    add_md("""---
## Langkah 1: Setup Lingkungan & Unduh Dataset UCI HAR (Otomatis)""")
    add_code("""import os
import time
import zipfile
import urllib.request
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.data import TensorDataset, DataLoader
from sklearn.metrics import accuracy_score, precision_recall_fscore_support

torch.manual_seed(42)
np.random.seed(42)
device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
print(f"Device aktif: {device}")

DATASET_DIR = "UCI HAR Dataset"
if not os.path.exists(DATASET_DIR):
    zip_url = "https://archive.ics.uci.edu/static/public/240/human+activity+recognition+using+smartphones.zip"
    print("Mengunduh dataset UCI HAR...")
    urllib.request.urlretrieve(zip_url, "har_dataset.zip")
    with zipfile.ZipFile("har_dataset.zip", "r") as z:
        z.extractall(".")
    if os.path.exists("UCI HAR Dataset.zip"):
        with zipfile.ZipFile("UCI HAR Dataset.zip", "r") as z:
            z.extractall(".")
    print("Dataset UCI HAR siap!")
else:
    print("Dataset UCI HAR sudah tersedia.")""")

    # Langkah 2: Load Data & Subject Split
    add_md("""---
## Langkah 2: Partisi Data Subject-Wise (Zero Data Leakage)
Memisahkan 30 subjek menjadi 16 subjek Training (5.459 sampel), 5 subjek Validation (1.893 sampel), dan 9 subjek Test (2.947 sampel).""")
    add_code("""with open(os.path.join(DATASET_DIR, "activity_labels.txt"), "r") as f:
    activity_labels = {int(p[0]): p[1] for p in [line.strip().split() for line in f if len(line.strip().split()) >= 2]}
ACTIVITY_NAMES = [activity_labels[i] for i in range(1, 7)]

X_tr_full = pd.read_csv(os.path.join(DATASET_DIR, "train", "X_train.txt"), sep=r"\\s+", header=None).values
y_tr_full = pd.read_csv(os.path.join(DATASET_DIR, "train", "y_train.txt"), sep=r"\\s+", header=None).values.squeeze()
sub_tr_full = pd.read_csv(os.path.join(DATASET_DIR, "train", "subject_train.txt"), sep=r"\\s+", header=None).values.squeeze()

X_test = pd.read_csv(os.path.join(DATASET_DIR, "test", "X_test.txt"), sep=r"\\s+", header=None).values
y_test = pd.read_csv(os.path.join(DATASET_DIR, "test", "y_test.txt"), sep=r"\\s+", header=None).values.squeeze() - 1

val_subs = [21, 27, 28, 29, 30]
tr_mask = ~np.isin(sub_tr_full, val_subs)
vl_mask = np.isin(sub_tr_full, val_subs)

X_train, y_train = X_tr_full[tr_mask], y_tr_full[tr_mask] - 1
X_val, y_val = X_tr_full[vl_mask], y_tr_full[vl_mask] - 1

print(f"Train: {X_train.shape} | Val: {X_val.shape} | Test: {X_test.shape}")
print(f"Kelas: {ACTIVITY_NAMES}")""")

    # Langkah 3: Subset Fitur GA (W13) & Model D (W14)
    add_md("""---
## Langkah 3: Rekonstruksi Model D (250 Fitur GA Minggu 13 + Hyperparameter PSO Minggu 14)""")
    add_code(f"""# 250 Indeks Fitur Terpilih oleh Genetic Algorithm (Seed Terbaik 123, Reduksi 55.44%)
GA_SELECTED_INDICES = {selected_indices}

# Hyperparameter Optimal Hasil PSO (Minggu 14)
PSO_BEST_CONFIG = {{
    "cnn_filters": 96,
    "kernel_size": 5,
    "lstm_units": 76,
    "dropout_rate": 0.45,
    "learning_rate": 0.00122,
}}

class ConfigurableCNNLSTM(nn.Module):
    def __init__(self, num_features, num_classes=6, cnn_filters=96, kernel_size=5, lstm_units=76, dropout_rate=0.45):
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

# Persiapkan DataLoader Model D (250 fitur GA)
tr_ld = DataLoader(TensorDataset(torch.tensor(X_train[:, GA_SELECTED_INDICES], dtype=torch.float32), torch.tensor(y_train, dtype=torch.long)), batch_size=64, shuffle=True)
vl_ld = DataLoader(TensorDataset(torch.tensor(X_val[:, GA_SELECTED_INDICES], dtype=torch.float32), torch.tensor(y_val, dtype=torch.long)), batch_size=64, shuffle=False)
ts_ld = DataLoader(TensorDataset(torch.tensor(X_test[:, GA_SELECTED_INDICES], dtype=torch.float32), torch.tensor(y_test, dtype=torch.long)), batch_size=256, shuffle=False)

model_d = ConfigurableCNNLSTM(num_features=len(GA_SELECTED_INDICES), **{{k: v for k, v in PSO_BEST_CONFIG.items() if k != "learning_rate"}}).to(device)
criterion = nn.CrossEntropyLoss()
optimizer = optim.Adam(model_d.parameters(), lr=PSO_BEST_CONFIG["learning_rate"])

best_val_f1, best_state = 0.0, None
for epoch in range(1, 13):
    model_d.train()
    for bx, by in tr_ld:
        bx, by = bx.to(device), by.to(device)
        optimizer.zero_grad()
        loss = criterion(model_d(bx), by)
        loss.backward()
        optimizer.step()

    model_d.eval()
    vp, vl = [], []
    with torch.no_grad():
        for bx, by in vl_ld:
            vp.extend(torch.argmax(model_d(bx.to(device)), dim=1).cpu().numpy())
            vl.extend(by.numpy())
    _, _, f1, _ = precision_recall_fscore_support(vl, vp, average="macro", zero_division=0)
    if f1 > best_val_f1:
        best_val_f1 = f1
        best_state = {{k: v.cpu().clone() for k, v in model_d.state_dict().items()}}
    print(f"Epoch [{{epoch:02d}}/12] Val Macro F1: {{f1*100:.2f}}%")

model_d.load_state_dict({{k: v.to(device) for k, v in best_state.items()}})
model_d.eval()

# Ekstraksi Probabilitas Softmax Model D pada Isolated Test Set
probs_list = []
with torch.no_grad():
    for bx, _ in ts_ld:
        probs_list.append(torch.softmax(model_d(bx.to(device)), dim=1).cpu().numpy())
test_probs = np.vstack(probs_list)
test_preds = np.argmax(test_probs, axis=1)
test_acc = accuracy_score(y_test, test_preds)
_, _, test_f1, _ = precision_recall_fscore_support(y_test, test_preds, average="macro", zero_division=0)
print(f"\\nEvaluasi Model D (Isolated Test Set): Accuracy = {{test_acc*100:.2f}}% | Macro F1 = {{test_f1*100:.2f}}%")""")

    # Langkah 4: Implementasi Mamdani Fuzzy Inference System (FIS)
    add_md("""---
## Langkah 4: Implementasi Mamdani Fuzzy Inference System (27 Aturan Lengkap)
* **Input 1**: `Max_Probability` ($P_{\\max} \\in [0, 100]\\%$) — `{Low, Medium, High}`
* **Input 2**: `Probability_Margin` ($\\Delta P = P_{(1)} - P_{(2)} \\in [0, 100]\\%$) — `{Ambiguous, Moderate, Distinct}`
* **Input 3**: `Kinematic_Consistency` ($K_{\\text{cons}} \\in [0, 100]\\%$) — `{Conflict, Transitional, Consistent}` (keselarasan kategori Statis/Dinamis terhadap energi sinyal akselerasi)
* **Output 1**: `Activity_Confidence` ($C_{\\text{act}} \\in [0, 100]\\%$) — `{Uncertain, Low_Review, Reliable, High_Trust}`
* **Output 2**: `State_Confidence` ($C_{\\text{state}} \\in [0, 100]\\%$) — `{Hold_Anomaly, Monitor, Stable}`""")

    add_code("""IDX_BODY_ACC_MAG_STD = 201
IDX_FREQ_ACC_MAG_MEAN = 502
STATIC_CLASS_IDS = {3, 4, 5}

def trimf(x, params):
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

def trapmf(x, params):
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

def eval_mf(val, mf_def):
    kind, params = mf_def
    arr = np.array([float(val)], dtype=float)
    return float(trimf(arr, params)[0] if kind == "trimf" else trapmf(arr, params)[0])

def eval_mf_curve(u, mf_def):
    kind, params = mf_def
    return trimf(u, params) if kind == "trimf" else trapmf(u, params)

class MamdaniHARFuzzySystem:
    def __init__(self, resolution=1001):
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
        self.rules = self._build_rules()

    def _build_rules(self):
        rules, rid = [], 1
        for p in ["Low", "Medium", "High"]:
            for m in ["Ambiguous", "Moderate", "Distinct"]:
                for k in ["Conflict", "Transitional", "Consistent"]:
                    if k == "Conflict":
                        act_out = "Low_Review" if (p == "High" and m == "Distinct") else "Uncertain"
                        state_out = "Hold_Anomaly"
                    elif k == "Transitional":
                        if p == "High" and m in ("Moderate", "Distinct"):
                            act_out, state_out = "Reliable", "Monitor"
                        elif p in ("High", "Medium"):
                            act_out, state_out = "Low_Review", "Monitor"
                        else:
                            act_out, state_out = "Uncertain", "Hold_Anomaly"
                    else:
                        if p == "High" and m == "Distinct":
                            act_out, state_out = "High_Trust", "Stable"
                        elif (p == "High" and m == "Moderate") or (p == "Medium" and m == "Distinct"):
                            act_out, state_out = "Reliable", "Stable"
                        elif p == "Medium" and m == "Moderate":
                            act_out, state_out = "Reliable", "Monitor"
                        elif (p == "High" and m == "Ambiguous") or (p == "Medium" and m == "Ambiguous") or (p == "Low" and m == "Distinct"):
                            act_out, state_out = "Low_Review", "Monitor"
                        else:
                            act_out, state_out = "Uncertain", "Hold_Anomaly"
                    rules.append({"rule_id": f"R{rid:02d}", "max_prob": p, "margin": m, "kinematic_cons": k, "activity_conf": act_out, "state_conf": state_out})
                    rid += 1
        return rules

    def infer(self, max_prob, margin, kinematic_cons):
        mu_p = {k: eval_mf(max_prob, v) for k, v in self.input_mfs["max_prob"].items()}
        mu_m = {k: eval_mf(margin, v) for k, v in self.input_mfs["margin"].items()}
        mu_k = {k: eval_mf(kinematic_cons, v) for k, v in self.input_mfs["kinematic_cons"].items()}
        agg_act, agg_state = np.zeros_like(self.u), np.zeros_like(self.u)
        for r in self.rules:
            alpha = min(mu_p[r["max_prob"]], mu_m[r["margin"]], mu_k[r["kinematic_cons"]])
            if alpha > 1e-6:
                agg_act = np.maximum(agg_act, np.minimum(alpha, self._out_act_curves[r["activity_conf"]]))
                agg_state = np.maximum(agg_state, np.minimum(alpha, self._out_state_curves[r["state_conf"]]))
        c_act = float(np.sum(self.u * agg_act) / np.sum(agg_act)) if np.sum(agg_act) > 1e-9 else 50.0
        c_state = float(np.sum(self.u * agg_state) / np.sum(agg_state)) if np.sum(agg_state) > 1e-9 else 50.0
        if kinematic_cons < 30.0 or c_act < 38.0 or c_state < 38.0:
            dec = "HOLD / RE-SAMPLE"
        elif c_act >= 75.0 and c_state >= 70.0:
            dec = "AUTO-EXECUTE"
        elif c_act >= 55.0 and c_state >= 52.0:
            dec = "ACCEPT WITH MONITORING"
        else:
            dec = "VERIFY / RE-CHECK"
        return {"activity_confidence": c_act, "state_confidence": c_state, "operational_decision": dec}

fis = MamdaniHARFuzzySystem()
print(f"Mamdani FIS siap dengan {len(fis.rules)} aturan lengkap!")""")

    # Langkah 5: Plot Membership Functions
    add_md("""---
## Langkah 5: Visualisasi Fungsi Keanggotaan Input & Output""")
    add_code("""fig, axes = plt.subplots(2, 3, figsize=(15, 7.5))
axes = axes.flatten()
specs = [
    ("Input 1: Max Probability (%)", fis.input_mfs["max_prob"]),
    ("Input 2: Probability Margin (%)", fis.input_mfs["margin"]),
    ("Input 3: Kinematic Consistency (%)", fis.input_mfs["kinematic_cons"]),
    ("Output 1: Activity Confidence (%)", fis.output_mfs["activity_conf"]),
    ("Output 2: State Confidence (%)", fis.output_mfs["state_conf"]),
]
for ax, (title, mfs) in zip(axes[:5], specs):
    for name, mf_def in mfs.items():
        y = eval_mf_curve(fis.u, mf_def)
        ax.plot(fis.u, y, linewidth=2, label=name)
        ax.fill_between(fis.u, 0, y, alpha=0.12)
    ax.set_title(title, fontweight="bold")
    ax.grid(True, linestyle="--", alpha=0.4)
    ax.legend()
axes[5].axis("off")
plt.tight_layout()
plt.show()""")

    # Langkah 6: Uji QA (Coverage, Monotonicity, Extreme Scenarios)
    add_md("""---
## Langkah 6: Quality Assurance (Uji Konsistensi Aturan & Skenario Ekstrem)""")
    add_code("""# 1. Uji Cakupan Ruang (11x11x11 = 1.331 titik)
grid = np.linspace(0, 100, 11)
dead_zones = sum(
    1 for p in grid for m in grid for k in grid
    if min(
        max(eval_mf(p, v) for v in fis.input_mfs["max_prob"].values()),
        max(eval_mf(m, v) for v in fis.input_mfs["margin"].values()),
        max(eval_mf(k, v) for v in fis.input_mfs["kinematic_cons"].values())
    ) <= 1e-6
)
print(f"Grid Coverage: {100*(1 - dead_zones/1331):.2f}% (Dead zones: {dead_zones})")

# 2. Uji 5 Skenario Ekstrem
scenarios = [
    ("S1_Perfect_Dynamic", 98.0, 95.0, 98.0),
    ("S2_Perfect_Static", 96.0, 92.0, 100.0),
    ("S3_Ambiguous_Posture", 52.0, 6.0, 92.0),
    ("S4_Kinematic_Conflict", 94.0, 88.0, 5.0),
    ("S5_Total_Noise", 22.0, 3.0, 15.0),
]
for sid, p, m, k in scenarios:
    out = fis.infer(p, m, k)
    print(f"  {sid:22s} -> ActConf={out['activity_confidence']:5.1f}% | StateConf={out['state_confidence']:5.1f}% | {out['operational_decision']}")""")

    # Langkah 7: Evaluasi End-to-End Model E pada Test Set
    add_md("""---
## Langkah 7: Evaluasi End-to-End Model E pada Isolated Test Set (2.947 Sampel)""")
    add_code("""sorted_p = np.sort(test_probs, axis=1)
pmax_arr = sorted_p[:, -1] * 100.0
margin_arr = (sorted_p[:, -1] - sorted_p[:, -2]) * 100.0
energy_arr = np.clip(((0.5 * (X_test[:, IDX_BODY_ACC_MAG_STD] + X_test[:, IDX_FREQ_ACC_MAG_MEAN])) + 1.0) / 2.0 * 100.0, 0.0, 100.0)

act_confs, state_confs, decisions = [], [], []
for i in range(len(X_test)):
    e = energy_arr[i]
    kc = 100.0 * np.clip(1.0 - (e - 8.0) / 30.0, 0.0, 1.0) if test_preds[i] in STATIC_CLASS_IDS else 100.0 * np.clip((e - 5.0) / 23.0, 0.0, 1.0)
    res_f = fis.infer(pmax_arr[i], margin_arr[i], kc)
    act_confs.append(res_f["activity_confidence"])
    state_confs.append(res_f["state_confidence"])
    decisions.append(res_f["operational_decision"])

df_e = pd.DataFrame({
    "is_correct": test_preds == y_test,
    "activity_confidence": act_confs,
    "state_confidence": state_confs,
    "decision": decisions,
})

print(f"Mean Activity Confidence (Prediksi Benar): {df_e[df_e['is_correct']]['activity_confidence'].mean():.2f}%")
print(f"Mean Activity Confidence (Prediksi Salah): {df_e[~df_e['is_correct']]['activity_confidence'].mean():.2f}%\\n")

for tier in ["AUTO-EXECUTE", "ACCEPT WITH MONITORING", "VERIFY / RE-CHECK", "HOLD / RE-SAMPLE"]:
    sub = df_e[df_e["decision"] == tier]
    acc_tier = sub["is_correct"].mean() * 100.0 if len(sub) > 0 else 0.0
    print(f"  {tier:23s}: {len(sub):4d} sampel ({100*len(sub)/len(df_e):5.2f}%) | Akurasi Riil Model D: {acc_tier:5.2f}%")""")

    nb = {
        "nbformat": 4,
        "nbformat_minor": 2,
        "metadata": {
            "kernelspec": {"display_name": "Python 3", "language": "python", "name": "python3"},
            "language_info": {"name": "python", "version": "3.10.0"},
        },
        "cells": cells,
    }
    with open(output_path, "w", encoding="utf-8") as f:
        json.dump(nb, f, indent=2)
    print(f"[SUKSES] Notebook Google Colab Minggu 15 dibuat: {output_path} ({len(cells)} cells)")


if __name__ == "__main__":
    b_dir = os.path.dirname(os.path.abspath(__file__))
    create_w15_notebook(
        os.path.join(b_dir, "W15_Fuzzy_Inference_and_Model_E_Integration.ipynb"),
        os.path.join(b_dir, "artifacts"),
    )
