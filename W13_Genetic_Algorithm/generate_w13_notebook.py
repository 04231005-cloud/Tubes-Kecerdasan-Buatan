import json
import os

def create_w13_notebook(output_path):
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
    add_md("""# 🧬 Tugas Besar Kecerdasan Buatan (TE2514031) - Kelompok 13
## Milestone Minggu 13: Genetic Algorithm (GA) Feature Selection & Model B (GA + CNN-LSTM)

* **Topik**: Human Activity Recognition from Smartphone Sensors (UCI ID 240)
* **Dosen Pengampu**: Ir. Muhammad Ridho Dewanto, S.T., M.T.
* **Institusi**: Institut Teknologi Kalimantan (ITK)
* **Anggota Kelompok 13**:
  1. Muhammad Haekal
  2. Ali Rizqi Nurpebrianto (GA Lead)
  3. Teodoro Junior Canoy
  4. Zuda Ersa Hidayat

---
### 🎯 Fokus Minggu 13:
1. Mengimplementasikan Genetic Algorithm untuk menyeleksi 561 fitur sensor.
2. Formulasi multi-objective fitness function (akurasi validasi vs efisiensi parsimoni).
3. Pengujian stokastik 3 independent random seeds (Seed 42, 123, 999).
4. Melatih dan mengevaluasi **Model B (GA + CNN-LSTM)** pada subset fitur terpilih.
5. Membandingkan performa Model A (Baseline 561 Fitur) vs Model B (GA Selected Fitur).""")

    # Cell 1: Setup & Data Ingestion
    add_md("""---
## Langkah 1: Setup Lingkungan & Unduh Dataset UCI HAR Otomatis""")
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
from sklearn.linear_model import RidgeClassifier
from sklearn.metrics import accuracy_score, precision_recall_fscore_support, confusion_matrix

device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
print(f"✅ Device aktif: {device}")
if torch.cuda.is_available():
    print(f"   Nama GPU: {torch.cuda.get_device_name(0)}")

# Unduh dataset otomatis jika belum ada
DATASET_DIR = "UCI HAR Dataset"
if not os.path.exists(DATASET_DIR):
    zip_url = "https://archive.ics.uci.edu/static/public/240/human+activity+recognition+using+smartphones.zip"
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
## Langkah 2: Membaca Dataset & Partisi Subject-Wise Bebas Leakage""")
    add_code("""# Baca Metadata
with open(os.path.join(DATASET_DIR, "activity_labels.txt"), "r") as f:
    activity_labels = {int(p[0]): p[1] for p in [line.strip().split() for line in f if len(line.strip().split()) >= 2]}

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
print(f"   • Test Set  : {X_test.shape[0]} sampel (9 subjek terisolasi)")
print(f"   • Total Fitur Awal: {len(feature_names)}")""")

    # Cell 3: GA Implementation
    add_md("""---
## Langkah 3: Implementasi Genetic Algorithm (Seleksi Fitur Multi-Objektif)""")
    add_code("""class GeneticAlgorithmFeatureSelector:
    def __init__(self, num_features=561, pop_size=20, generations=8, 
                 crossover_rate=0.8, mutation_rate=0.02, alpha=0.85, seed=42):
        self.num_features = num_features
        self.pop_size = pop_size
        self.generations = generations
        self.crossover_rate = crossover_rate
        self.mutation_rate = mutation_rate
        self.alpha = alpha
        self.seed = seed
        np.random.seed(seed)
        
    def _fitness_function(self, chromosome, X_tr, y_tr, X_val, y_val, evaluator):
        selected_idx = np.where(chromosome == 1)[0]
        if len(selected_idx) == 0:
            return 0.0, 0.0, 0
        evaluator.fit(X_tr[:, selected_idx], y_tr)
        val_acc = evaluator.score(X_val[:, selected_idx], y_val)
        parsimony = 1.0 - (len(selected_idx) / self.num_features)
        fitness = self.alpha * val_acc + (1.0 - self.alpha) * parsimony
        return fitness, val_acc, len(selected_idx)

    def run(self, X_tr, y_tr, X_val, y_val):
        print(f"\\n🧬 [GA Seed={self.seed}] Memulai evolusi...")
        evaluator = RidgeClassifier(alpha=1.0, random_state=self.seed)
        population = np.random.choice([0, 1], size=(self.pop_size, self.num_features), p=[0.5, 0.5])
        
        best_overall_fitness = -1.0
        best_chromosome = None
        history = {"gen": [], "best_fitness": [], "val_acc": [], "num_selected": []}
        
        for gen in range(1, self.generations + 1):
            fits, accs, counts = [], [], []
            for i in range(self.pop_size):
                fit, acc, cnt = self._fitness_function(population[i], X_tr, y_tr, X_val, y_val, evaluator)
                fits.append(fit)
                accs.append(acc)
                counts.append(cnt)
                if fit > best_overall_fitness:
                    best_overall_fitness = fit
                    best_chromosome = population[i].copy()
                    
            fits = np.array(fits)
            b_idx = np.argmax(fits)
            history["gen"].append(gen)
            history["best_fitness"].append(float(fits[b_idx]))
            history["val_acc"].append(float(accs[b_idx]))
            history["num_selected"].append(int(counts[b_idx]))
            
            print(f"  Gen [{gen:02d}/{self.generations:02d}] Best Fit: {fits[b_idx]:.4f} | Val Acc: {accs[b_idx]*100:.2f}% | Fitur: {counts[b_idx]}/561")
            
            # Elitism
            new_pop = [population[b_idx].copy()]
            while len(new_pop) < self.pop_size:
                # Tournament 3
                t1 = np.random.choice(self.pop_size, 3, replace=False)
                parent1 = population[t1[np.argmax(fits[t1])]]
                t2 = np.random.choice(self.pop_size, 3, replace=False)
                parent2 = population[t2[np.argmax(fits[t2])]]
                
                # Two-Point Crossover
                if np.random.rand() < self.crossover_rate:
                    pt1, pt2 = sorted(np.random.choice(self.num_features, 2, replace=False))
                    child = np.concatenate([parent1[:pt1], parent2[pt1:pt2], parent1[pt2:]])
                else:
                    child = parent1.copy()
                    
                # Bit-Flip Mutation
                mut = np.random.rand(self.num_features) < self.mutation_rate
                child = np.logical_xor(child, mut).astype(int)
                new_pop.append(child)
                
            population = np.array(new_pop)
            
        return best_chromosome, best_overall_fitness, history""")

    # Cell 4: Multi-Seed Execution
    add_md("""---
## Langkah 4: Eksperimen Multi-Seed GA (Seed 42, 123, 999)""")
    add_code("""seeds = [42, 123, 999]
multi_seed_runs = []

for s in seeds:
    ga = GeneticAlgorithmFeatureSelector(num_features=561, pop_size=20, generations=8, seed=s)
    best_chrom, best_fit, hist = ga.run(X_train, y_train, X_val, y_val)
    multi_seed_runs.append({
        "seed": s, "best_chrom": best_chrom, "best_fit": best_fit,
        "num_selected": int(np.sum(best_chrom)), "history": hist
    })

# Plot Kurva Konvergensi Multi-Seed
plt.figure(figsize=(8, 4))
colors = ["#1F4E79", "#28A745", "#E26D5C"]
for i, r in enumerate(multi_seed_runs):
    plt.plot(r["history"]["gen"], r["history"]["best_fitness"], marker='o', label=f"Seed {r['seed']} (Best: {r['best_fit']:.4f})", color=colors[i])
plt.title("Kurva Konvergensi Multi-Seed GA", fontweight="bold")
plt.xlabel("Generasi")
plt.ylabel("Best Fitness")
plt.grid(True, linestyle="--", alpha=0.6)
plt.legend()
plt.tight_layout()
plt.show()

# Pilih Solusi Terbaik dari Seluruh Seed
best_overall_run = max(multi_seed_runs, key=lambda x: x["best_fit"])
best_chromosome = best_overall_run["best_chrom"]
selected_indices = np.where(best_chromosome == 1)[0]
print(f"\\n🏆 Solusi Terbaik: Seed {best_overall_run['seed']}")
print(f"   • Fitur Terpilih : {len(selected_indices)} dari 561 fitur")
print(f"   • Rasio Reduksi  : {(1.0 - len(selected_indices)/561)*100:.1f}%")""")

    # Cell 5: Train Model B
    add_md("""---
## Langkah 5: Pelatihan dan Evaluasi Model B (GA + CNN-LSTM)""")
    add_code("""class CNNLSTM(nn.Module):
    def __init__(self, num_features, num_classes=6, cnn_filters=64, lstm_units=64, dropout_rate=0.3):
        super(CNNLSTM, self).__init__()
        self.conv1 = nn.Conv1d(1, cnn_filters, kernel_size=5, padding=2)
        self.bn1 = nn.BatchNorm1d(cnn_filters)
        self.relu = nn.ReLU()
        self.pool = nn.MaxPool1d(2)
        self.lstm = nn.LSTM(cnn_filters, lstm_units, num_layers=1, batch_first=True)
        self.dropout = nn.Dropout(dropout_rate)
        self.fc = nn.Linear(lstm_units, num_classes)

    def forward(self, x):
        x = x.unsqueeze(1)
        x = self.pool(self.relu(self.bn1(self.conv1(x))))
        x = x.permute(0, 2, 1)
        _, (hn, _) = self.lstm(x)
        return self.fc(self.dropout(hn[-1]))

# Siapkan Data Loaders Model B (Hanya Fitur Terpilih GA)
X_tr_ga = X_train[:, selected_indices]
X_vl_ga = X_val[:, selected_indices]
X_ts_ga = X_test[:, selected_indices]

tr_ld_B = DataLoader(TensorDataset(torch.tensor(X_tr_ga, dtype=torch.float32), torch.tensor(y_train, dtype=torch.long)), batch_size=64, shuffle=True)
vl_ld_B = DataLoader(TensorDataset(torch.tensor(X_vl_ga, dtype=torch.float32), torch.tensor(y_val, dtype=torch.long)), batch_size=64, shuffle=False)
ts_ld_B = DataLoader(TensorDataset(torch.tensor(X_ts_ga, dtype=torch.float32), torch.tensor(y_test_shifted, dtype=torch.long)), batch_size=64, shuffle=False)

model_B = CNNLSTM(num_features=len(selected_indices), num_classes=6).to(device)
criterion = nn.CrossEntropyLoss()
optimizer = optim.Adam(model_B.parameters(), lr=0.001)

print("🚀 Memulai Pelatihan Model B (GA + CNN-LSTM)...")
best_f1_B = 0.0
for epoch in range(1, 13):
    model_B.train()
    for bx, by in tr_ld_B:
        bx, by = bx.to(device), by.to(device)
        optimizer.zero_grad()
        loss = criterion(model_B(bx), by)
        loss.backward()
        optimizer.step()
        
    model_B.eval()
    vp, vl = [], []
    with torch.no_grad():
        for bx, by in vl_ld_B:
            bx, by = bx.to(device), by.to(device)
            vp.extend(torch.argmax(model_B(bx), dim=1).cpu().numpy())
            vl.extend(by.cpu().numpy())
    v_acc = accuracy_score(vl, vp)
    _, _, v_f1, _ = precision_recall_fscore_support(vl, vp, average="macro", zero_division=0)
    print(f"Epoch [{epoch:02d}/12] Val Acc: {v_acc*100:.2f}% | Val Macro F1: {v_f1*100:.2f}%")
    if v_f1 > best_f1_B:
        best_f1_B = v_f1
        torch.save(model_B.state_dict(), "model_b_best.pt")

# Evaluasi pada Isolated Test Set
model_B.load_state_dict(torch.load("model_b_best.pt", map_location=device))
model_B.eval()
tp, tl = [], []
with torch.no_grad():
    for bx, by in ts_ld_B:
        bx, by = bx.to(device), by.to(device)
        tp.extend(torch.argmax(model_B(bx), dim=1).cpu().numpy())
        tl.extend(by.cpu().numpy())

acc_B = accuracy_score(tl, tp)
prec_B, rec_B, f1_B, _ = precision_recall_fscore_support(tl, tp, average="macro", zero_division=0)

print("\\n" + "=" * 50)
print("📊 HASIL EVALUASI MODEL B (GA + CNN-LSTM) PADA TEST SET")
print("=" * 50)
print(f" Test Accuracy  : {acc_B * 100:.2f}%")
print(f" Test Precision : {prec_B * 100:.2f}%")
print(f" Test Recall    : {rec_B * 100:.2f}%")
print(f" Test Macro F1  : {f1_B * 100:.2f}%")
print("=" * 50)""")

    # Cell 6: Model A vs B Comparison
    add_md("""---
## Langkah 6: Tabel Komparasi Empiris: Model A (Baseline) vs Model B (GA + NN)""")
    add_code("""comp_df = pd.DataFrame([
    {
        "Model": "Model A (Baseline)",
        "Komponen": "561 Fitur (Tanpa Seleksi)",
        "Akurasi Test": "87.95%",
        "Macro F1": "87.66%",
        "Reduksi Fitur": "0% (561 Fitur)"
    },
    {
        "Model": "Model B (GA + NN)",
        "Komponen": f"{len(selected_indices)} Fitur Terpilih GA",
        "Akurasi Test": f"{acc_B*100:.2f}%",
        "Macro F1": f"{f1_B*100:.2f}%",
        "Reduksi Fitur": f"{(1 - len(selected_indices)/561)*100:.1f}% ({len(selected_indices)} Fitur)"
    }
])
display(comp_df)

# Confusion Matrix Model B
cm = confusion_matrix(tl, tp)
plt.figure(figsize=(7, 5))
plt.imshow(cm, cmap=plt.cm.Greens)
plt.title("Confusion Matrix Model B (GA + CNN-LSTM)")
plt.colorbar()
ticks = np.arange(6)
plt.xticks(ticks, [activity_labels[i] for i in range(1, 7)], rotation=30, ha="right")
plt.yticks(ticks, [activity_labels[i] for i in range(1, 7)])
plt.xlabel("Predicted Label")
plt.ylabel("True Label")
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
    out_nb = r"E:\SEMESTER 7\Kecerdasan Buatan\Tubes Kecerdasan Buatan\Instruksi\W13_Genetic_Algorithm\W13_GA_Feature_Selection_and_Model_B.ipynb"
    create_w13_notebook(out_nb)
