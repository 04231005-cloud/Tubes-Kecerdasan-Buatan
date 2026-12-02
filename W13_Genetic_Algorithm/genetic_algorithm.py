"""
=============================================================================
TUGAS BESAR KECERDASAN BUATAN (TE2514031) - SEMESTER GASAL 2026/2027
Kelompok 13: Human Activity Recognition from Smartphone Sensors
Minggu 13: Genetic Algorithm (GA) Feature Selection & Model B (GA + CNN-LSTM)
=============================================================================
"""

import os
import json
import time
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.data import TensorDataset, DataLoader
from sklearn.linear_model import RidgeClassifier
from sklearn.metrics import accuracy_score, precision_recall_fscore_support, confusion_matrix

# ---------------------------------------------------------------------------
# 1. Konfigurasi Path & Device
# ---------------------------------------------------------------------------
DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")
BASE_DIR = os.path.dirname(os.path.abspath(__file__))
WORKSPACE_ROOT = os.path.abspath(os.path.join(BASE_DIR, ".."))
DATA_PATH = os.path.join(WORKSPACE_ROOT, "W12_Data_Preprocessing_Baseline", "preprocessed_har_data.npz")
PLOTS_DIR = os.path.join(BASE_DIR, "plots")
os.makedirs(PLOTS_DIR, exist_ok=True)

MODEL_B_SAVE_PATH = os.path.join(BASE_DIR, "model_b_ga_cnn_lstm.pt")
GA_RESULTS_PATH = os.path.join(BASE_DIR, "ga_results.json")
COMPARISON_PATH = os.path.join(BASE_DIR, "model_comparison_w13.json")
FEATURE_SELECTION_CSV = os.path.join(BASE_DIR, "ga_selected_features.csv")

# ---------------------------------------------------------------------------
# 2. Arsitektur CNN-LSTM Fleksibel untuk Model B
# ---------------------------------------------------------------------------
class CNNLSTM(nn.Module):
    def __init__(self, num_features, num_classes=6, cnn_filters=64, lstm_units=64, dropout_rate=0.3):
        super(CNNLSTM, self).__init__()
        self.conv1 = nn.Conv1d(in_channels=1, out_channels=cnn_filters, kernel_size=5, stride=1, padding=2)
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
        # x: (batch_size, num_features) -> (batch_size, 1, num_features)
        x = x.unsqueeze(1)
        x = self.conv1(x)
        x = self.bn1(x)
        x = self.relu(x)
        x = self.pool(x)
        
        # Reshape untuk LSTM: (batch_size, seq_len, cnn_filters)
        x = x.permute(0, 2, 1)
        lstm_out, (hn, _) = self.lstm(x)
        last_hidden = hn[-1]
        out = self.dropout(last_hidden)
        logits = self.fc(out)
        return logits

# ---------------------------------------------------------------------------
# 3. Algoritma Genetika (GA) untuk Seleksi Fitur
# ---------------------------------------------------------------------------
class GeneticAlgorithmFeatureSelector:
    """
    Genetic Algorithm untuk seleksi fitur multi-objektif:
    Memaksimalkan akurasi validasi sekaligus meminimalkan jumlah fitur terpilih.
    """
    def __init__(self, num_features=561, pop_size=20, generations=10, 
                 crossover_rate=0.8, mutation_rate=0.02, alpha=0.85, seed=42):
        self.num_features = num_features
        self.pop_size = pop_size
        self.generations = generations
        self.crossover_rate = crossover_rate
        self.mutation_rate = mutation_rate
        self.alpha = alpha  # Bobot trade-off akurasi vs reduksi fitur
        self.seed = seed
        np.random.seed(seed)
        
    def _fitness_function(self, chromosome, X_tr, y_tr, X_val, y_val, evaluator):
        selected_idx = np.where(chromosome == 1)[0]
        if len(selected_idx) == 0:
            return 0.0, 0.0, 0
        
        # Evaluasi subset fitur menggunakan evaluator cepat (Logistic Regression)
        evaluator.fit(X_tr[:, selected_idx], y_tr)
        val_acc = evaluator.score(X_val[:, selected_idx], y_val)
        
        # Rasio reduksi fitur (semakin sedikit fitur yang dipilih, semakin tinggi skor parsimony)
        feature_ratio = len(selected_idx) / self.num_features
        parsimony = 1.0 - feature_ratio
        
        fitness = self.alpha * val_acc + (1.0 - self.alpha) * parsimony
        return fitness, val_acc, len(selected_idx)

    def run(self, X_tr, y_tr, X_val, y_val):
        print(f"\n[GA Run Seed={self.seed}] Memulai pencarian seleksi fitur...")
        start_time = time.time()
        evaluator = RidgeClassifier(alpha=1.0, random_state=self.seed)
        
        # Inisialisasi Populasi: 50% probabilitas awal pemilihan fitur
        population = np.random.choice([0, 1], size=(self.pop_size, self.num_features), p=[0.5, 0.5])
        
        best_overall_fitness = -1.0
        best_chromosome = None
        best_val_acc = 0.0
        best_num_feats = self.num_features
        
        history = {
            "gen": [],
            "best_fitness": [],
            "mean_fitness": [],
            "best_val_acc": [],
            "num_selected": []
        }
        
        for gen in range(1, self.generations + 1):
            fitness_list = []
            val_acc_list = []
            feat_count_list = []
            
            for i in range(self.pop_size):
                fit, acc, count = self._fitness_function(population[i], X_tr, y_tr, X_val, y_val, evaluator)
                fitness_list.append(fit)
                val_acc_list.append(acc)
                feat_count_list.append(count)
                
                if fit > best_overall_fitness:
                    best_overall_fitness = fit
                    best_chromosome = population[i].copy()
                    best_val_acc = acc
                    best_num_feats = count
                    
            fitness_arr = np.array(fitness_list)
            gen_best_fit = np.max(fitness_arr)
            gen_mean_fit = np.mean(fitness_arr)
            gen_best_idx = np.argmax(fitness_arr)
            
            history["gen"].append(gen)
            history["best_fitness"].append(float(gen_best_fit))
            history["mean_fitness"].append(float(gen_mean_fit))
            history["best_val_acc"].append(float(val_acc_list[gen_best_idx]))
            history["num_selected"].append(int(feat_count_list[gen_best_idx]))
            
            print(f"  Gen [{gen:02d}/{self.generations:02d}] "
                  f"Best Fit: {gen_best_fit:.4f} | Mean Fit: {gen_mean_fit:.4f} | "
                  f"Val Acc: {val_acc_list[gen_best_idx]*100:.2f}% | Fitur: {feat_count_list[gen_best_idx]}/{self.num_features}")
            
            # Elitism: Simpan kromosom terbaik secara langsung
            new_population = [population[gen_best_idx].copy()]
            
            # Crossover & Mutasi untuk generasi berikutnya
            while len(new_population) < self.pop_size:
                # Tournament Selection (k=3)
                t_idx1 = np.random.choice(self.pop_size, 3, replace=False)
                parent1 = population[t_idx1[np.argmax(fitness_arr[t_idx1])]]
                
                t_idx2 = np.random.choice(self.pop_size, 3, replace=False)
                parent2 = population[t_idx2[np.argmax(fitness_arr[t_idx2])]]
                
                # Two-Point Crossover
                if np.random.rand() < self.crossover_rate:
                    pt1, pt2 = sorted(np.random.choice(self.num_features, 2, replace=False))
                    child1 = np.concatenate([parent1[:pt1], parent2[pt1:pt2], parent1[pt2:]])
                    child2 = np.concatenate([parent2[:pt1], parent1[pt1:pt2], parent2[pt2:]])
                else:
                    child1, child2 = parent1.copy(), parent2.copy()
                    
                # Bit-Flip Mutation
                mut_mask1 = np.random.rand(self.num_features) < self.mutation_rate
                child1 = np.logical_xor(child1, mut_mask1).astype(int)
                
                mut_mask2 = np.random.rand(self.num_features) < self.mutation_rate
                child2 = np.logical_xor(child2, mut_mask2).astype(int)
                
                new_population.append(child1)
                if len(new_population) < self.pop_size:
                    new_population.append(child2)
                    
            population = np.array(new_population)
            
        elapsed_time = time.time() - start_time
        print(f"[GA Run Seed={self.seed}] Selesai dalam {elapsed_time:.2f} detik. "
              f"Fitur terpilih: {best_num_feats} ({best_num_feats/self.num_features*100:.1f}%), Val Acc: {best_val_acc*100:.2f}%")
              
        return {
            "seed": self.seed,
            "best_fitness": float(best_overall_fitness),
            "best_val_acc": float(best_val_acc),
            "num_selected": int(best_num_feats),
            "reduction_pct": float((1.0 - best_num_feats / self.num_features) * 100),
            "best_chromosome": best_chromosome,
            "history": history,
            "elapsed_seconds": elapsed_time
        }

# ---------------------------------------------------------------------------
# 4. Pelatihan dan Evaluasi Model B (GA + CNN-LSTM)
# ---------------------------------------------------------------------------
def train_model_b(X_tr, y_tr, X_vl, y_vl, X_ts, y_ts, activity_names, epochs=12, batch_size=64, lr=0.001):
    num_features = X_tr.shape[1]
    num_classes = len(activity_names)
    print("\n" + "=" * 70)
    print(f" PELATIHAN MODEL B: GA + CNN-LSTM ({num_features} FITUR TERPILIH)")
    print(f" Device: {DEVICE}")
    print("=" * 70)
    
    tr_loader = DataLoader(TensorDataset(torch.tensor(X_tr, dtype=torch.float32), torch.tensor(y_tr, dtype=torch.long)), batch_size=batch_size, shuffle=True)
    vl_loader = DataLoader(TensorDataset(torch.tensor(X_vl, dtype=torch.float32), torch.tensor(y_vl, dtype=torch.long)), batch_size=batch_size, shuffle=False)
    ts_loader = DataLoader(TensorDataset(torch.tensor(X_ts, dtype=torch.float32), torch.tensor(y_ts, dtype=torch.long)), batch_size=batch_size, shuffle=False)
    
    model = CNNLSTM(num_features=num_features, num_classes=num_classes).to(DEVICE)
    criterion = nn.CrossEntropyLoss()
    optimizer = optim.Adam(model.parameters(), lr=lr)
    
    best_val_f1 = 0.0
    history = {"train_loss": [], "val_loss": [], "train_acc": [], "val_acc": []}
    start_train = time.time()
    
    for epoch in range(1, epochs + 1):
        model.train()
        r_loss, correct, total = 0.0, 0, 0
        for bx, by in tr_loader:
            bx, by = bx.to(DEVICE), by.to(DEVICE)
            optimizer.zero_grad()
            out = model(bx)
            loss = criterion(out, by)
            loss.backward()
            optimizer.step()
            r_loss += loss.item() * bx.size(0)
            preds = torch.argmax(out, dim=1)
            correct += (preds == by).sum().item()
            total += by.size(0)
            
        tr_loss = r_loss / total
        tr_acc = correct / total
        
        # Validasi
        model.eval()
        v_preds, v_labels, v_loss = [], [], 0.0
        with torch.no_grad():
            for bx, by in vl_loader:
                bx, by = bx.to(DEVICE), by.to(DEVICE)
                out = model(bx)
                loss = criterion(out, by)
                v_loss += loss.item() * bx.size(0)
                v_preds.extend(torch.argmax(out, dim=1).cpu().numpy())
                v_labels.extend(by.cpu().numpy())
                
        vl_loss = v_loss / len(v_labels)
        vl_acc = accuracy_score(v_labels, v_preds)
        _, _, vl_f1, _ = precision_recall_fscore_support(v_labels, v_preds, average="macro", zero_division=0)
        
        history["train_loss"].append(tr_loss)
        history["val_loss"].append(vl_loss)
        history["train_acc"].append(tr_acc)
        history["val_acc"].append(vl_acc)
        
        print(f"Epoch [{epoch:02d}/{epochs:02d}] "
              f"Train Loss: {tr_loss:.4f} | Train Acc: {tr_acc*100:.2f}% || "
              f"Val Loss: {vl_loss:.4f} | Val Acc: {vl_acc*100:.2f}% | Val F1: {vl_f1*100:.2f}%")
        
        if vl_f1 > best_val_f1:
            best_val_f1 = vl_f1
            torch.save({
                "model_state_dict": model.state_dict(),
                "num_features": int(num_features),
                "num_classes": int(num_classes),
                "best_val_f1": float(best_val_f1),
                "activity_names": [str(x) for x in activity_names]
            }, MODEL_B_SAVE_PATH)
            
    train_time = time.time() - start_train
    print(f"\n[INFO] Checkpoint Model B disimpan di: {MODEL_B_SAVE_PATH}")
    
    # Evaluasi pada Isolated Test Set (Bebas Leakage)
    checkpoint = torch.load(MODEL_B_SAVE_PATH, map_location=DEVICE, weights_only=False)
    model.load_state_dict(checkpoint["model_state_dict"])
    model.eval()
    
    t_preds, t_labels, t_loss = [], [], 0.0
    with torch.no_grad():
        for bx, by in ts_loader:
            bx, by = bx.to(DEVICE), by.to(DEVICE)
            out = model(bx)
            loss = criterion(out, by)
            t_loss += loss.item() * bx.size(0)
            t_preds.extend(torch.argmax(out, dim=1).cpu().numpy())
            t_labels.extend(by.cpu().numpy())
            
    test_loss = t_loss / len(t_labels)
    test_acc = accuracy_score(t_labels, t_preds)
    test_prec, test_rec, test_f1, _ = precision_recall_fscore_support(
        t_labels, t_preds, average="macro", zero_division=0
    )
    cm = confusion_matrix(t_labels, t_preds)
    
    return {
        "model_name": "Model B (GA + CNN-LSTM)",
        "num_features": int(num_features),
        "accuracy": float(test_acc),
        "precision": float(test_prec),
        "recall": float(test_rec),
        "f1_score": float(test_f1),
        "loss": float(test_loss),
        "train_time_seconds": float(train_time),
        "confusion_matrix": cm.tolist(),
        "history": history
    }, cm, np.array(t_preds), np.array(t_labels)

# ---------------------------------------------------------------------------
# 5. Visualisasi & Ekspor Laporan
# ---------------------------------------------------------------------------
def plot_results(multi_seed_results, model_a_metrics, model_b_metrics, cm_b, activity_names):
    # 1. Plot Konvergensi Multi-Seed GA
    fig, ax = plt.subplots(figsize=(8, 4.5))
    colors = ["#1F4E79", "#28A745", "#E26D5C"]
    
    for idx, res in enumerate(multi_seed_results):
        gens = res["history"]["gen"]
        best_fits = res["history"]["best_fitness"]
        ax.plot(gens, best_fits, marker='o', label=f"Seed {res['seed']} (Best Fit: {res['best_fitness']:.4f})", 
                color=colors[idx % len(colors)], linewidth=2)
                
    ax.set_title("Kurva Konvergensi Fitness Genetic Algorithm (Multi-Seed)", fontsize=12, fontweight="bold")
    ax.set_xlabel("Generasi", fontsize=10)
    ax.set_ylabel("Nilai Fitness (Akurasi & Reduksi)", fontsize=10)
    ax.grid(True, linestyle="--", alpha=0.6)
    ax.legend()
    plt.tight_layout()
    conv_path = os.path.join(PLOTS_DIR, "ga_convergence_multiseed.png")
    plt.savefig(conv_path, dpi=300)
    plt.close()
    print(f"[INFO] Plot konvergensi disimpan di: {conv_path}")

    # 2. Plot Perbandingan Fitur: Model A (561) vs Model B (GA Selected)
    fig, ax = plt.subplots(figsize=(6, 4))
    bars = ax.bar(["Model A (Semua Fitur)", "Model B (GA Selected)"], 
                  [561, model_b_metrics["num_features"]], 
                  color=["#6C757D", "#17A2B8"], width=0.45)
    ax.set_ylabel("Jumlah Fitur")
    ax.set_title("Efisiensi Reduksi Fitur melalui Genetic Algorithm", fontweight="bold")
    ax.set_ylim(0, 650)
    for bar in bars:
        yval = bar.get_height()
        ax.text(bar.get_x() + bar.get_width()/2.0, yval + 15, f"{int(yval)} Fitur", ha='center', va='bottom', fontweight='bold')
    # Label reduksi persen
    red_pct = (1.0 - model_b_metrics["num_features"] / 561) * 100
    ax.text(1, model_b_metrics["num_features"] / 2, f"Reduksi: {red_pct:.1f}%", ha='center', va='center', color='white', fontweight='bold', fontsize=11)
    plt.tight_layout()
    feat_path = os.path.join(PLOTS_DIR, "ga_feature_reduction_bar.png")
    plt.savefig(feat_path, dpi=300)
    plt.close()
    print(f"[INFO] Plot reduksi fitur disimpan di: {feat_path}")

    # 3. Plot Perbandingan Metrik: Model A vs Model B
    fig, ax = plt.subplots(figsize=(8, 4.5))
    metrics_names = ["Akurasi (%)", "Precision (%)", "Recall (%)", "Macro F1 (%)"]
    vals_A = [model_a_metrics["accuracy"]*100, model_a_metrics["precision"]*100, model_a_metrics["recall"]*100, model_a_metrics["f1_score"]*100]
    vals_B = [model_b_metrics["accuracy"]*100, model_b_metrics["precision"]*100, model_b_metrics["recall"]*100, model_b_metrics["f1_score"]*100]
    
    x = np.arange(len(metrics_names))
    width = 0.35
    ax.bar(x - width/2, vals_A, width, label="Model A (Baseline - 561 Fitur)", color="#6C757D")
    ax.bar(x + width/2, vals_B, width, label=f"Model B (GA+NN - {model_b_metrics['num_features']} Fitur)", color="#28A745")
    ax.set_xticks(x)
    ax.set_xticklabels(metrics_names, fontsize=10)
    ax.set_ylim(80, 100)
    ax.set_ylabel("Nilai Metrik (%)", fontsize=10)
    ax.set_title("Perbandingan Performa Empiris: Model A vs Model B", fontsize=12, fontweight="bold")
    ax.legend(loc="lower right")
    ax.grid(axis='y', linestyle='--', alpha=0.6)
    plt.tight_layout()
    comp_path = os.path.join(PLOTS_DIR, "model_a_vs_model_b_metrics.png")
    plt.savefig(comp_path, dpi=300)
    plt.close()
    print(f"[INFO] Plot komparasi metrik disimpan di: {comp_path}")

    # 4. Confusion Matrix Model B
    fig, ax = plt.subplots(figsize=(8, 6))
    im = ax.imshow(cm_b, interpolation="nearest", cmap=plt.cm.Greens)
    ax.figure.colorbar(im, ax=ax)
    ax.set(
        xticks=np.arange(cm_b.shape[1]),
        yticks=np.arange(cm_b.shape[0]),
        xticklabels=activity_names,
        yticklabels=activity_names,
        title="Confusion Matrix - Model B (GA + CNN-LSTM)",
        ylabel="True Label (Aktual)",
        xlabel="Predicted Label (Prediksi)"
    )
    plt.setp(ax.get_xticklabels(), rotation=30, ha="right", rotation_mode="anchor")
    thresh = cm_b.max() / 2.0
    for i in range(cm_b.shape[0]):
        for j in range(cm_b.shape[1]):
            ax.text(j, i, format(cm_b[i, j], "d"), ha="center", va="center", color="white" if cm_b[i, j] > thresh else "black")
    plt.tight_layout()
    cm_path = os.path.join(PLOTS_DIR, "model_b_confusion_matrix.png")
    plt.savefig(cm_path, dpi=300)
    plt.close()
    print(f"[INFO] Plot Confusion Matrix Model B disimpan di: {cm_path}")

# ---------------------------------------------------------------------------
# 6. Eksekusi Utama Minggu 13
# ---------------------------------------------------------------------------
def main():
    print("=" * 70)
    print(" PIPELINE MINGGU 13: GENETIC ALGORITHM & MODEL B (KELOMPOK 13)")
    print("=" * 70)
    
    # 1. Load Data Preprocessing Bebas Leakage
    data = np.load(DATA_PATH, allow_pickle=True)
    X_train = data["X_train"]
    y_train = data["y_train"] - 1 # Shift index label 1..6 -> 0..5
    X_val = data["X_val"]
    y_val = data["y_val"] - 1
    X_test = data["X_test"]
    y_test = data["y_test"] - 1
    feature_names = [str(f) for f in data["feature_names"]]
    activity_names = [str(a) for a in data["activity_names"]]
    
    print(f"[INFO] Data Train : {X_train.shape[0]} sampel | Val: {X_val.shape[0]} | Test: {X_test.shape[0]}")
    print(f"[INFO] Total Fitur Awal: {len(feature_names)}")
    
    # 2. Load Metrik Model A dari Minggu 12
    model_a_json_path = os.path.join(WORKSPACE_ROOT, "W12_Data_Preprocessing_Baseline", "baseline_metrics.json")
    with open(model_a_json_path, "r") as f:
        model_a_metrics = json.load(f)
    print(f"[INFO] Metrik Model A (Baseline): Akurasi={model_a_metrics['accuracy']*100:.2f}%, F1={model_a_metrics['f1_score']*100:.2f}%")
    
    # 3. Eksperimen Stokastik GA (3 Independent Runs / Seeds)
    seeds = [42, 123, 999]
    multi_seed_results = []
    
    for s in seeds:
        ga = GeneticAlgorithmFeatureSelector(
            num_features=len(feature_names),
            pop_size=20,
            generations=8,
            crossover_rate=0.8,
            mutation_rate=0.02,
            alpha=0.85,
            seed=s
        )
        res = ga.run(X_train, y_train, X_val, y_val)
        multi_seed_results.append(res)
        
    # Analisis Statistik Multi-Seed (Best, Mean, Std Dev)
    fit_scores = [r["best_fitness"] for r in multi_seed_results]
    feat_counts = [r["num_selected"] for r in multi_seed_results]
    acc_scores = [r["best_val_acc"] for r in multi_seed_results]
    
    stats_ga = {
        "best_fitness_max": float(np.max(fit_scores)),
        "best_fitness_mean": float(np.mean(fit_scores)),
        "best_fitness_std": float(np.std(fit_scores)),
        "num_selected_best": int(feat_counts[np.argmax(fit_scores)]),
        "num_selected_mean": float(np.mean(feat_counts)),
        "num_selected_std": float(np.std(feat_counts)),
        "val_acc_best": float(np.max(acc_scores)),
        "val_acc_mean": float(np.mean(acc_scores)),
        "val_acc_std": float(np.std(acc_scores))
    }
    
    print("\n" + "=" * 50)
    print(" STATISTIK MULTI-SEED GA (3 INDEPENDENT RUNS)")
    print("=" * 50)
    print(f" Fitness Best/Mean/Std : {stats_ga['best_fitness_max']:.4f} / {stats_ga['best_fitness_mean']:.4f} / {stats_ga['best_fitness_std']:.4f}")
    print(f" Fitur Terpilih (Best) : {stats_ga['num_selected_best']} dari 561 (Mean: {stats_ga['num_selected_mean']:.1f} ± {stats_ga['num_selected_std']:.1f})")
    print(f" Val Acc Best/Mean/Std : {stats_ga['val_acc_best']*100:.2f}% / {stats_ga['val_acc_mean']*100:.2f}% / {stats_ga['val_acc_std']*100:.2f}%")
    
    # Ambil Kromosom Terbaik dari Run Terbaik
    best_run_idx = np.argmax(fit_scores)
    best_chrom = multi_seed_results[best_run_idx]["best_chromosome"]
    selected_indices = np.where(best_chrom == 1)[0]
    
    # 4. Ekspor Tabel Fitur Sebelum vs Sesudah
    df_features = pd.DataFrame({
        "Feature_Index": range(len(feature_names)),
        "Feature_Name": feature_names,
        "Selected_by_GA": best_chrom.astype(bool),
        "Domain": ["Frequency" if f.startswith("f") else "Time" for f in feature_names],
        "Sensor": ["Gyroscope" if "Gyro" in f else "Accelerometer" for f in feature_names]
    })
    df_features.to_csv(FEATURE_SELECTION_CSV, index=False)
    print(f"[INFO] Tabel fitur tersimpan di: {FEATURE_SELECTION_CSV}")
    
    # 5. Pelatihan Model B (GA + CNN-LSTM) pada Subset Fitur Terpilih
    X_tr_ga = X_train[:, selected_indices]
    X_vl_ga = X_val[:, selected_indices]
    X_ts_ga = X_test[:, selected_indices]
    
    model_b_metrics, cm_b, preds_b, labels_b = train_model_b(
        X_tr_ga, y_train, X_vl_ga, y_val, X_ts_ga, y_test, activity_names, epochs=12, batch_size=64, lr=0.001
    )
    
    # 6. Plotting
    plot_results(multi_seed_results, model_a_metrics, model_b_metrics, cm_b, activity_names)
    
    # 7. Ekspor Tabel Komparasi Model A vs Model B
    comparison_summary = {
        "model_a": {
            "name": "Model A (Baseline CNN-LSTM)",
            "num_features": 561,
            "accuracy": float(model_a_metrics["accuracy"]),
            "precision": float(model_a_metrics["precision"]),
            "recall": float(model_a_metrics["recall"]),
            "f1_score": float(model_a_metrics["f1_score"]),
            "reduction_pct": 0.0
        },
        "model_b": {
            "name": "Model B (GA + CNN-LSTM)",
            "num_features": int(len(selected_indices)),
            "accuracy": float(model_b_metrics["accuracy"]),
            "precision": float(model_b_metrics["precision"]),
            "recall": float(model_b_metrics["recall"]),
            "f1_score": float(model_b_metrics["f1_score"]),
            "reduction_pct": float((1.0 - len(selected_indices) / 561) * 100),
            "train_time_seconds": float(model_b_metrics["train_time_seconds"])
        },
        "ga_statistics": stats_ga,
        "selected_indices": selected_indices.tolist()
    }
    
    with open(COMPARISON_PATH, "w") as f:
        json.dump(comparison_summary, f, indent=4)
        
    # Simpan hasil log GA
    clean_multi_seed = []
    for r in multi_seed_results:
        clean_multi_seed.append({
            "seed": r["seed"],
            "best_fitness": r["best_fitness"],
            "best_val_acc": r["best_val_acc"],
            "num_selected": r["num_selected"],
            "reduction_pct": r["reduction_pct"],
            "elapsed_seconds": r["elapsed_seconds"],
            "history": r["history"]
        })
    with open(GA_RESULTS_PATH, "w") as f:
        json.dump(clean_multi_seed, f, indent=4)
        
    print(f"[INFO] Rekap komparasi disimpan di: {COMPARISON_PATH}")
    print(f"[INFO] Log hasil GA disimpan di: {GA_RESULTS_PATH}")
    print("\n" + "=" * 50)
    print(" RINGKASAN HASIL EVALUASI MINGGU 13")
    print("=" * 50)
    print(f" Model A (Baseline): 561 Fitur -> Test Acc: {model_a_metrics['accuracy']*100:.2f}% | Test F1: {model_a_metrics['f1_score']*100:.2f}%")
    print(f" Model B (GA + NN) : {len(selected_indices)} Fitur (Reduksi {(1-len(selected_indices)/561)*100:.1f}%) -> Test Acc: {model_b_metrics['accuracy']*100:.2f}% | Test F1: {model_b_metrics['f1_score']*100:.2f}%")
    print("=" * 50)
    print("[SUKSES] Seluruh eksperimen Minggu 13 selesai dijalankan!")

if __name__ == "__main__":
    main()
