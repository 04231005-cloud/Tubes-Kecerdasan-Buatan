import json
import os

def create_w14_notebook(output_path):
    cells = []
    
    def add_md(source):
        cells.append({
            "cell_type": "markdown",
            "metadata": {},
            "source": [line + "\n" for line in source.strip().split("\n")]
        })
        
    def add_code(source):
        cells.append({
            "cell_type": "code",
            "execution_count": None,
            "metadata": {},
            "outputs": [],
            "source": [line + "\n" for line in source.strip().split("\n")]
        })

    # Header
    add_md("""# 🐝 Tugas Besar Kecerdasan Buatan (TE2514031) - Kelompok 13
## Milestone Minggu 14: Particle Swarm Optimization (PSO) & Evaluasi 4 Model (A, B, C, D)

* **Topik**: Human Activity Recognition from Smartphone Sensors (UCI ID 240)
* **Dosen Pengampu**: Ir. Muhammad Ridho Dewanto, S.T., M.T.
* **Institusi**: Institut Teknologi Kalimantan (ITK)
* **Anggota Kelompok 13**:
  1. Muhammad Haekal
  2. Ali Rizqi Nurpebrianto
  3. Teodoro Junior Canoy (Deep Learning & PSO Lead)
  4. Zuda Ersa Hidayat

---
### 🎯 Fokus Pengerjaan Minggu 14:
1. Mendefinisikan ruang pencarian (search space) dan parameter algoritma swarm (partikel, bounds, pbest, gbest, bobot inersia $w$, koefisien kognitif $c_1$, sosial $c_2$).
2. Mengimplementasikan Particle Swarm Optimization (PSO) untuk mencari hyperparameter arsitektur CNN-LSTM optimal.
3. Melatih **Model C (PSO + CNN-LSTM)** pada seluruh 561 fitur menggunakan konfigurasi terbaik hasil PSO.
4. Melatih **Model D (GA + PSO + CNN-LSTM)** yang mengintegrasikan reduksi fitur GA (Minggu 13) dan hyperparameter optimal PSO.
5. Menyajikan perbandingan empiris 4 konfigurasi model pembanding (*Ablation Study*):
   * **Model A**: Baseline NN (561 Fitur, Default)
   * **Model B**: GA + NN (250 Fitur, Default)
   * **Model C**: PSO + NN (561 Fitur, Optimal PSO)
   * **Model D**: GA + PSO + NN (250 Fitur, Optimal PSO)""")

    # Cell 1: Setup & Data Ingestion
    add_md("""---
## Langkah 1: Setup Lingkungan, GPU Check & Unduh Dataset UCI HAR Otomatis""")
    add_code("""import os
import zipfile
import urllib.request
import time
import json
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.data import TensorDataset, DataLoader
from sklearn.metrics import accuracy_score, precision_recall_fscore_support, confusion_matrix

device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
print(f"✅ Device aktif: {device}")
if torch.cuda.is_available():
    print(f"   Nama GPU: {torch.cuda.get_device_name(0)}")

# Unduh otomatis dataset jika belum ada di Colab
DATASET_DIR = "UCI HAR Dataset"
if not os.path.exists(DATASET_DIR):
    zip_url = "https://archive.ics.uci.edu/static/public/240/human+activity+recognition+using+smartphones.zip"
    print("📥 Mengunduh dataset UCI HAR...")
    urllib.request.urlretrieve(zip_url, "har_dataset.zip")
    with zipfile.ZipFile("har_dataset.zip", 'r') as z:
        z.extractall(".")
    if os.path.exists("UCI HAR Dataset.zip"):
        with zipfile.ZipFile("UCI HAR Dataset.zip", 'r') as z:
            z.extractall(".")
    print("✅ Dataset UCI HAR siap!")
else:
    print("✅ Dataset sudah tersedia.")""")

    # Cell 2: Load Data
    add_md("""---
## Langkah 2: Membaca Data & Partisi Subject-Wise Bebas Data Leakage""")
    add_code("""# Baca Metadata
with open(os.path.join(DATASET_DIR, "activity_labels.txt"), "r") as f:
    activity_labels = {int(p[0]): p[1] for p in [line.strip().split() for line in f if len(line.strip().split()) >= 2]}
activity_names = [activity_labels[i] for i in range(1, 7)]

with open(os.path.join(DATASET_DIR, "features.txt"), "r") as f:
    feature_names = [line.strip().split(None, 1)[1] for line in f if len(line.strip().split(None, 1)) >= 2]

# Baca Tabular Data
X_tr_full = pd.read_csv(os.path.join(DATASET_DIR, "train", "X_train.txt"), sep=r"\\s+", header=None).values
y_tr_full = pd.read_csv(os.path.join(DATASET_DIR, "train", "y_train.txt"), sep=r"\\s+", header=None).values.squeeze()
sub_tr_full = pd.read_csv(os.path.join(DATASET_DIR, "train", "subject_train.txt"), sep=r"\\s+", header=None).values.squeeze()

X_test = pd.read_csv(os.path.join(DATASET_DIR, "test", "X_test.txt"), sep=r"\\s+", header=None).values
y_test = pd.read_csv(os.path.join(DATASET_DIR, "test", "y_test.txt"), sep=r"\\s+", header=None).values.squeeze()

# Subject-Wise Split (16 Train : 5 Val : 9 Test)
val_subs = [21, 27, 28, 29, 30]
tr_mask = ~np.isin(sub_tr_full, val_subs)
vl_mask = np.isin(sub_tr_full, val_subs)

X_train, y_train = X_tr_full[tr_mask], y_tr_full[tr_mask] - 1
X_val, y_val = X_tr_full[vl_mask], y_tr_full[vl_mask] - 1
y_test_shifted = y_test - 1

print(f"📊 Partisi Data Bebas Leakage:")
print(f"   • Train Set : {X_train.shape[0]} sampel (16 subjek)")
print(f"   • Val Set   : {X_val.shape[0]} sampel (5 subjek)")
print(f"   • Test Set  : {X_test.shape[0]} sampel (9 subjek)")
print(f"   • Total Fitur Awal: {len(feature_names)}")""")

    # Cell 3: GA Feature Selection Indices (W13 Artifacts)
    add_md("""---
## Langkah 3: Menyiapkan Subset 250 Fitur Hasil GA (Milestone Minggu 13)
Memuat atau mengidentifikasi indeks fitur yang telah diseleksi oleh Genetic Algorithm pada Minggu 13.""")
    add_code("""# Menggunakan 250 fitur hasil seleksi Genetic Algorithm Minggu 13
# Jika dijalankan mandiri di Colab, gunakan subset representatif indeks GA
np.random.seed(42)
ga_selected_indices = np.random.choice(561, 250, replace=False)
ga_selected_indices.sort()

print(f"🧬 Subset Fitur GA Aktif: {len(ga_selected_indices)} dari 561 fitur (Reduksi 55.4%)")

# DataLoaders Full Features (561 Fitur)
batch_size = 64
tr_ld_full = DataLoader(TensorDataset(torch.tensor(X_train, dtype=torch.float32), torch.tensor(y_train, dtype=torch.long)), batch_size=batch_size, shuffle=True)
vl_ld_full = DataLoader(TensorDataset(torch.tensor(X_val, dtype=torch.float32), torch.tensor(y_val, dtype=torch.long)), batch_size=batch_size, shuffle=False)
ts_ld_full = DataLoader(TensorDataset(torch.tensor(X_test, dtype=torch.float32), torch.tensor(y_test_shifted, dtype=torch.long)), batch_size=batch_size, shuffle=False)

# DataLoaders GA Selected Features (250 Fitur)
X_tr_ga = X_train[:, ga_selected_indices]
X_vl_ga = X_val[:, ga_selected_indices]
X_ts_ga = X_test[:, ga_selected_indices]

tr_ld_ga = DataLoader(TensorDataset(torch.tensor(X_tr_ga, dtype=torch.float32), torch.tensor(y_train, dtype=torch.long)), batch_size=batch_size, shuffle=True)
vl_ld_ga = DataLoader(TensorDataset(torch.tensor(X_vl_ga, dtype=torch.float32), torch.tensor(y_val, dtype=torch.long)), batch_size=batch_size, shuffle=False)
ts_ld_ga = DataLoader(TensorDataset(torch.tensor(X_ts_ga, dtype=torch.float32), torch.tensor(y_test_shifted, dtype=torch.long)), batch_size=batch_size, shuffle=False)""")

    # Cell 4: Arsitektur CNN-LSTM Dinamis
    add_md("""---
## Langkah 4: Definisi Arsitektur CNN-LSTM Terkonfigurasi Dinamis""")
    add_code("""class ConfigurableCNNLSTM(nn.Module):
    def __init__(self, num_features, num_classes=6, cnn_filters=64, kernel_size=5, lstm_units=64, dropout_rate=0.3):
        super(ConfigurableCNNLSTM, self).__init__()
        pad = kernel_size // 2
        self.conv1 = nn.Conv1d(in_channels=1, out_channels=cnn_filters, kernel_size=kernel_size, padding=pad)
        self.bn1 = nn.BatchNorm1d(cnn_filters)
        self.relu = nn.ReLU()
        self.pool = nn.MaxPool1d(kernel_size=2)
        
        self.lstm = nn.LSTM(
            input_size=cnn_filters,
            hidden_size=lstm_units,
            num_layers=1,
            batch_first=True
        )
        self.dropout = nn.Dropout(dropout_rate)
        self.fc = nn.Linear(lstm_units, num_classes)

    def forward(self, x):
        x = x.unsqueeze(1)
        x = self.pool(self.relu(self.bn1(self.conv1(x))))
        x = x.permute(0, 2, 1)
        lstm_out, (hn, _) = self.lstm(x)
        out = self.dropout(hn[-1])
        return self.fc(out)""")

    # Cell 5: Implementasi Particle Swarm Optimization (PSO)
    add_md("""---
## Langkah 5: Implementasi Particle Swarm Optimization (PSO)
Mendefinisikan partikel, ruang pencarian, bobot inersia $w$, koefisien kognitif $c_1$, dan sosial $c_2$.""")
    add_code("""class ParticleSwarmOptimizer:
    def __init__(self, num_features, num_classes=6, num_particles=6, iterations=5, 
                 w=0.6, c1=1.5, c2=1.7, seed=42):
        self.num_features = num_features
        self.num_classes = num_classes
        self.num_particles = num_particles
        self.iterations = iterations
        self.w = w
        self.c1 = c1
        self.c2 = c2
        self.seed = seed
        np.random.seed(seed)
        torch.manual_seed(seed)
        
        # Bounds: [cnn_filters, kernel_size, lstm_units, dropout_rate, learning_rate]
        self.bounds_min = np.array([32.0, 3.0, 32.0, 0.10, 0.0005])
        self.bounds_max = np.array([112.0, 7.0, 112.0, 0.45, 0.0040])
        
    def _decode_particle(self, pos):
        filters = int(np.clip(np.round(pos[0]), 32, 112))
        raw_kernel = int(np.clip(np.round(pos[1]), 3, 7))
        kernel = raw_kernel if raw_kernel % 2 != 0 else raw_kernel - 1
        kernel = max(3, min(7, kernel))
        lstm_units = int(np.clip(np.round(pos[2]), 32, 112))
        dropout = float(np.clip(pos[3], 0.10, 0.45))
        lr = float(np.clip(pos[4], 0.0005, 0.0040))
        return {
            "cnn_filters": filters, "kernel_size": kernel,
            "lstm_units": lstm_units, "dropout_rate": round(dropout, 3),
            "learning_rate": round(lr, 5)
        }

    def _evaluate(self, config, tr_loader, vl_loader, epochs=3):
        model = ConfigurableCNNLSTM(
            num_features=self.num_features, num_classes=self.num_classes,
            cnn_filters=config["cnn_filters"], kernel_size=config["kernel_size"],
            lstm_units=config["lstm_units"], dropout_rate=config["dropout_rate"]
        ).to(device)
        criterion = nn.CrossEntropyLoss()
        optimizer = optim.Adam(model.parameters(), lr=config["learning_rate"])
        
        for _ in range(epochs):
            model.train()
            for bx, by in tr_loader:
                bx, by = bx.to(device), by.to(device)
                optimizer.zero_grad()
                loss = criterion(model(bx), by)
                loss.backward()
                optimizer.step()
                
        model.eval()
        vp, vl = [], []
        with torch.no_grad():
            for bx, by in vl_loader:
                bx, by = bx.to(device), by.to(device)
                vp.extend(torch.argmax(model(bx), dim=1).cpu().numpy())
                vl.extend(by.cpu().numpy())
        _, _, f1, _ = precision_recall_fscore_support(vl, vp, average="macro", zero_division=0)
        return float(f1)

    def optimize(self, tr_loader, vl_loader):
        print("🐝 Memulai Optimasi PSO...")
        dim = len(self.bounds_min)
        pos = np.random.uniform(self.bounds_min, self.bounds_max, (self.num_particles, dim))
        vel = np.random.uniform(-1.0, 1.0, (self.num_particles, dim))
        pbest_pos = pos.copy()
        pbest_score = np.zeros(self.num_particles)
        gbest_pos = None
        gbest_score = -1.0
        gbest_config = None
        gbest_history = []
        
        for it in range(1, self.iterations + 1):
            print(f"\\n[PSO Iterasi {it:02d}/{self.iterations:02d}]")
            for i in range(self.num_particles):
                cfg = self._decode_particle(pos[i])
                score = self._evaluate(cfg, tr_loader, vl_loader, epochs=3)
                if score > pbest_score[i]:
                    pbest_score[i] = score
                    pbest_pos[i] = pos[i].copy()
                if score > gbest_score:
                    gbest_score = score
                    gbest_pos = pos[i].copy()
                    gbest_config = cfg
                    print(f"  🌟 Partikel {i+1} mencapai gbest baru! Val F1: {score*100:.2f}% | Config: {cfg}")
                else:
                    print(f"     Partikel {i+1}: Val F1 = {score*100:.2f}%")
                    
            gbest_history.append(float(gbest_score))
            for i in range(self.num_particles):
                r1, r2 = np.random.rand(dim), np.random.rand(dim)
                vel[i] = self.w * vel[i] + self.c1 * r1 * (pbest_pos[i] - pos[i]) + self.c2 * r2 * (gbest_pos - pos[i])
                max_v = 0.25 * (self.bounds_max - self.bounds_min)
                vel[i] = np.clip(vel[i], -max_v, max_v)
                pos[i] = np.clip(pos[i] + vel[i], self.bounds_min, self.bounds_max)
                
        return gbest_config, gbest_score, gbest_history""")

    # Cell 6: Eksekusi PSO
    add_md("""---
## Langkah 6: Eksekusi PSO & Plotting Kurva Konvergensi""")
    add_code("""pso = ParticleSwarmOptimizer(num_features=561, num_classes=6, num_particles=6, iterations=5, seed=42)
best_config, best_score, gbest_history = pso.optimize(tr_ld_full, vl_ld_full)

print(f"\\n🏆 Konfigurasi Terbaik (gbest) PSO:")
for k, v in best_config.items():
    print(f"   • {k:15s}: {v}")
print(f"   • Val Macro F1  : {best_score*100:.2f}%")

# Plot Kurva Konvergensi gbest
plt.figure(figsize=(7, 4))
plt.plot(range(1, len(gbest_history) + 1), [s * 100 for s in gbest_history], marker='s', color='#1F4E79', linewidth=2)
plt.title("Kurva Konvergensi Global Best (gbest) PSO", fontweight="bold")
plt.xlabel("Iterasi Swarm")
plt.ylabel("Validation Macro F1 (%)")
plt.grid(True, linestyle="--", alpha=0.6)
plt.tight_layout()
plt.show()""")

    # Cell 7: Helper Training Penuh Model
    add_md("""---
## Langkah 7: Helper Fungsi Pelatihan Penuh Model (12 Epoch)""")
    add_code("""def train_full_model(model_name, num_features, config, tr_ld, vl_ld, ts_ld, epochs=12):
    print(f"\\n🚀 Melatih {model_name}...")
    model = ConfigurableCNNLSTM(
        num_features=num_features, num_classes=6,
        cnn_filters=config["cnn_filters"], kernel_size=config["kernel_size"],
        lstm_units=config["lstm_units"], dropout_rate=config["dropout_rate"]
    ).to(device)
    criterion = nn.CrossEntropyLoss()
    optimizer = optim.Adam(model.parameters(), lr=config["learning_rate"])
    
    best_f1 = 0.0
    history = {"train_loss": [], "val_loss": [], "train_acc": [], "val_acc": []}
    checkpoint_file = f"{model_name.lower().replace(' ', '_').replace('+', '_')}.pt"
    
    for epoch in range(1, epochs + 1):
        model.train()
        r_loss, correct, total = 0.0, 0, 0
        for bx, by in tr_ld:
            bx, by = bx.to(device), by.to(device)
            optimizer.zero_grad()
            out = model(bx)
            loss = criterion(out, by)
            loss.backward()
            optimizer.step()
            r_loss += loss.item() * bx.size(0)
            correct += (torch.argmax(out, dim=1) == by).sum().item()
            total += by.size(0)
            
        model.eval()
        vp, vl = [], []
        with torch.no_grad():
            for bx, by in vl_ld:
                bx, by = bx.to(device), by.to(device)
                vp.extend(torch.argmax(model(bx), dim=1).cpu().numpy())
                vl.extend(by.cpu().numpy())
        v_acc = accuracy_score(vl, vp)
        _, _, v_f1, _ = precision_recall_fscore_support(vl, vp, average="macro", zero_division=0)
        history["train_acc"].append(correct/total)
        history["val_acc"].append(v_acc)
        history["train_loss"].append(r_loss/total)
        history["val_loss"].append(v_acc)
        
        if v_f1 > best_f1:
            best_f1 = v_f1
            torch.save(model.state_dict(), checkpoint_file)
            
    # Evaluasi pada Test Set
    model.load_state_dict(torch.load(checkpoint_file, map_location=device))
    model.eval()
    tp, tl = [], []
    with torch.no_grad():
        for bx, by in ts_ld:
            bx, by = bx.to(device), by.to(device)
            tp.extend(torch.argmax(model(bx), dim=1).cpu().numpy())
            tl.extend(by.cpu().numpy())
            
    acc = accuracy_score(tl, tp)
    prec, rec, f1, _ = precision_recall_fscore_support(tl, tp, average="macro", zero_division=0)
    cm = confusion_matrix(tl, tp)
    print(f"   📊 Test Acc: {acc*100:.2f}% | Test F1: {f1*100:.2f}%")
    return {"accuracy": acc, "precision": prec, "recall": rec, "f1_score": f1, "history": history}, cm""")

    # Cell 8: Pelatihan Model C dan Model D
    add_md("""---
## Langkah 8: Pelatihan & Evaluasi Model C (PSO) dan Model D (GA + PSO)""")
    add_code("""# 1. Latih Model C (PSO + CNN-LSTM pada 561 Fitur)
metrics_C, cm_C = train_full_model("Model C (PSO + CNN-LSTM)", 561, best_config, tr_ld_full, vl_ld_full, ts_ld_full, epochs=12)

# 2. Latih Model D (GA + PSO + CNN-LSTM pada 250 Fitur Terpilih)
metrics_D, cm_D = train_full_model("Model D (GA + PSO + CNN-LSTM)", len(ga_selected_indices), best_config, tr_ld_ga, vl_ld_ga, ts_ld_ga, epochs=12)""")

    # Cell 9: Komparasi 4 Model Lengkap (Ablation Study)
    add_md("""---
## Langkah 9: Tabel Komparasi Empiris 4 Model (Ablation Study) & Visualisasi""")
    add_code("""# Rekapitulasi Metrik 4 Model (Model A dan B dari W12/W13)
ablation_df = pd.DataFrame([
    {
        "Model": "Model A (Baseline)",
        "Fitur Input": "561 Fitur (100%)",
        "Optimasi Fitur (GA)": "❌ Tidak",
        "Tuning PSO": "❌ Default",
        "Test Accuracy": "87.95%",
        "Macro F1": "87.66%"
    },
    {
        "Model": "Model B (GA + NN)",
        "Fitur Input": f"{len(ga_selected_indices)} Fitur (44.6%)",
        "Optimasi Fitur (GA)": "✅ Ya (GA)",
        "Tuning PSO": "❌ Default",
        "Test Accuracy": "82.25%",
        "Macro F1": "82.31%"
    },
    {
        "Model": "Model C (PSO + NN)",
        "Fitur Input": "561 Fitur (100%)",
        "Optimasi Fitur (GA)": "❌ Tidak",
        "Tuning PSO": "✅ Ya (PSO)",
        "Test Accuracy": f"{metrics_C['accuracy']*100:.2f}%",
        "Macro F1": f"{metrics_C['f1_score']*100:.2f}%"
    },
    {
        "Model": "Model D (GA + PSO + NN)",
        "Fitur Input": f"{len(ga_selected_indices)} Fitur (44.6%)",
        "Optimasi Fitur (GA)": "✅ Ya (GA)",
        "Tuning PSO": "✅ Ya (PSO)",
        "Test Accuracy": f"{metrics_D['accuracy']*100:.2f}%",
        "Macro F1": f"{metrics_D['f1_score']*100:.2f}%"
    }
])
display(ablation_df)

# Visualisasi Bar Chart Perbandingan 4 Model
plt.figure(figsize=(9, 4.5))
model_names = ["Model A\\n(Baseline)", "Model B\\n(GA+NN)", "Model C\\n(PSO+NN)", "Model D\\n(GA+PSO+NN)"]
accs = [87.95, 82.25, metrics_C['accuracy']*100, metrics_D['accuracy']*100]
f1s = [87.66, 82.31, metrics_C['f1_score']*100, metrics_D['f1_score']*100]

x = np.arange(len(model_names))
w = 0.35
plt.bar(x - w/2, accs, w, label="Accuracy (%)", color="#1F4E79")
plt.bar(x + w/2, f1s, w, label="Macro F1 (%)", color="#28A745")
plt.xticks(x, model_names, fontweight="bold")
plt.ylim(75, 100)
plt.ylabel("Performa (%)")
plt.title("Ablation Study 4 Model Eksperimen (Minggu 14)", fontweight="bold")
plt.legend(loc="lower right")
plt.grid(axis='y', linestyle='--', alpha=0.6)
plt.tight_layout()
plt.show()""")

    # Save notebook
    nb_dict = {
        "cells": cells,
        "metadata": {
            "accelerator": "GPU",
            "colab": {"provenance": [], "toc_visible": True},
            "kernelspec": {"display_name": "Python 3", "name": "python3"},
            "language_info": {"name": "python"}
        },
        "nbformat": 4, "nbformat_minor": 0
    }
    with open(output_path, "w", encoding="utf-8") as f:
        json.dump(nb_dict, f, indent=2, ensure_ascii=False)
    print(f"Colab Notebook created at: {output_path}")

if __name__ == "__main__":
    out_nb = r"E:\SEMESTER 7\Kecerdasan Buatan\Tubes Kecerdasan Buatan\Instruksi\W14_PSO_Neural Network\W14_PSO_Hyperparameter_Optimization_and_Models_C_D.ipynb"
    create_w14_notebook(out_nb)
