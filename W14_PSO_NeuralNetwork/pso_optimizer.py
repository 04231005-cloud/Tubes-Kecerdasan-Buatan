"""
=============================================================================
TUGAS BESAR KECERDASAN BUATAN (TE2514031) - SEMESTER GASAL 2026/2027
Kelompok 13: Human Activity Recognition from Smartphone Sensors
Minggu 14: Particle Swarm Optimization (PSO) & Evaluasi 4 Model (A, B, C, D)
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
from sklearn.metrics import accuracy_score, precision_recall_fscore_support, confusion_matrix

# ---------------------------------------------------------------------------
# 1. Konfigurasi Device & Path
# ---------------------------------------------------------------------------
DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")
BASE_DIR = os.path.dirname(os.path.abspath(__file__))
WORKSPACE_ROOT = os.path.abspath(os.path.join(BASE_DIR, ".."))
DATA_PATH = os.path.join(WORKSPACE_ROOT, "W12_Data_Preprocessing_Baseline", "preprocessed_har_data.npz")
W12_METRICS_PATH = os.path.join(WORKSPACE_ROOT, "W12_Data_Preprocessing_Baseline", "baseline_metrics.json")
W13_COMPARISON_PATH = os.path.join(WORKSPACE_ROOT, "W13_Genetic_Algorithm", "model_comparison_w13.json")

PLOTS_DIR = os.path.join(BASE_DIR, "plots")
os.makedirs(PLOTS_DIR, exist_ok=True)

MODEL_C_SAVE_PATH = os.path.join(BASE_DIR, "model_c_pso_cnn_lstm.pt")
MODEL_D_SAVE_PATH = os.path.join(BASE_DIR, "model_d_ga_pso_cnn_lstm.pt")
PSO_RESULTS_PATH = os.path.join(BASE_DIR, "pso_results.json")
COMPARISON_PATH = os.path.join(BASE_DIR, "model_comparison_w14.json")

# ---------------------------------------------------------------------------
# 2. Arsitektur CNN-LSTM Terkonfigurasi Dinamis
# ---------------------------------------------------------------------------
class ConfigurableCNNLSTM(nn.Module):
    def __init__(self, num_features, num_classes=6, cnn_filters=64, kernel_size=5, lstm_units=64, dropout_rate=0.3):
        super(ConfigurableCNNLSTM, self).__init__()
        # Padding 'same' agar output feature map terjaga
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
# 3. Particle Swarm Optimization (PSO) untuk Hyperparameter CNN-LSTM
# ---------------------------------------------------------------------------
class ParticleSwarmOptimizer:
    """
    PSO untuk mencari hyperparameter optimal CNN-LSTM:
    Dimensi pencarian:
    0: cnn_filters [32 .. 112]
    1: kernel_size [3, 5, 7]
    2: lstm_units [32 .. 112]
    3: dropout_rate [0.10 .. 0.45]
    4: learning_rate [0.0005 .. 0.0040]
    """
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
        
        # Batas ruang pencarian (bounds): [filters, kernel, lstm, dropout, lr]
        self.bounds_min = np.array([32.0, 3.0, 32.0, 0.10, 0.0005])
        self.bounds_max = np.array([112.0, 7.0, 112.0, 0.45, 0.0040])
        
    def _decode_particle(self, pos):
        filters = int(np.clip(np.round(pos[0]), 32, 112))
        # Pastikan kernel size ganjil (3, 5, atau 7)
        raw_kernel = int(np.clip(np.round(pos[1]), 3, 7))
        kernel = raw_kernel if raw_kernel % 2 != 0 else raw_kernel - 1
        kernel = max(3, min(7, kernel))
        
        lstm_units = int(np.clip(np.round(pos[2]), 32, 112))
        dropout = float(np.clip(pos[3], 0.10, 0.45))
        lr = float(np.clip(pos[4], 0.0005, 0.0040))
        
        return {
            "cnn_filters": filters,
            "kernel_size": kernel,
            "lstm_units": lstm_units,
            "dropout_rate": round(dropout, 3),
            "learning_rate": round(lr, 5)
        }

    def _evaluate_particle(self, config, tr_loader, vl_loader, epochs=3):
        # Evaluasi cepat 3 epoch untuk mengukur fitness partikel
        model = ConfigurableCNNLSTM(
            num_features=self.num_features,
            num_classes=self.num_classes,
            cnn_filters=config["cnn_filters"],
            kernel_size=config["kernel_size"],
            lstm_units=config["lstm_units"],
            dropout_rate=config["dropout_rate"]
        ).to(DEVICE)
        
        criterion = nn.CrossEntropyLoss()
        optimizer = optim.Adam(model.parameters(), lr=config["learning_rate"])
        
        for _ in range(epochs):
            model.train()
            for bx, by in tr_loader:
                bx, by = bx.to(DEVICE), by.to(DEVICE)
                optimizer.zero_grad()
                loss = criterion(model(bx), by)
                loss.backward()
                optimizer.step()
                
        # Evaluasi pada validation set
        model.eval()
        v_preds, v_labels = [], []
        with torch.no_grad():
            for bx, by in vl_loader:
                bx, by = bx.to(DEVICE), by.to(DEVICE)
                out = model(bx)
                v_preds.extend(torch.argmax(out, dim=1).cpu().numpy())
                v_labels.extend(by.cpu().numpy())
                
        _, _, f1, _ = precision_recall_fscore_support(v_labels, v_preds, average="macro", zero_division=0)
        acc = accuracy_score(v_labels, v_preds)
        return float(f1), float(acc)

    def optimize(self, tr_loader, vl_loader):
        print("\n" + "=" * 70)
        print(" MEMULAI PARTICLE SWARM OPTIMIZATION (PSO)")
        print(f" Swarm Size: {self.num_particles} Partikel | Iterasi: {self.iterations} | Device: {DEVICE}")
        print("=" * 70)
        
        # Inisialisasi posisi dan kecepatan partikel
        dim = len(self.bounds_min)
        pos = np.random.uniform(self.bounds_min, self.bounds_max, (self.num_particles, dim))
        vel = np.random.uniform(-1.0, 1.0, (self.num_particles, dim))
        
        pbest_pos = pos.copy()
        pbest_score = np.zeros(self.num_particles)
        
        gbest_pos = None
        gbest_score = -1.0
        gbest_config = None
        
        history = {
            "iteration": [],
            "gbest_score": [],
            "gbest_config": [],
            "particle_positions": []
        }
        
        start_time = time.time()
        
        for it in range(1, self.iterations + 1):
            iter_scores = []
            iter_positions = []
            print(f"\n[PSO Iterasi {it:02d}/{self.iterations:02d}] Mengevaluasi seluruh partikel...")
            
            for i in range(self.num_particles):
                cfg = self._decode_particle(pos[i])
                score, acc = self._evaluate_particle(cfg, tr_loader, vl_loader, epochs=3)
                iter_scores.append(score)
                iter_positions.append({
                    "particle_id": i + 1,
                    "config": cfg,
                    "val_f1": score,
                    "val_acc": acc
                })
                
                # Update Personal Best (pbest)
                if score > pbest_score[i]:
                    pbest_score[i] = score
                    pbest_pos[i] = pos[i].copy()
                    
                # Update Global Best (gbest)
                if score > gbest_score:
                    gbest_score = score
                    gbest_pos = pos[i].copy()
                    gbest_config = cfg
                    print(f"  🌟 Partikel {i+1} mencapai gbest baru! Val F1: {score*100:.2f}% | Config: {cfg}")
                else:
                    print(f"     Partikel {i+1}: Val F1 = {score*100:.2f}% | Config: {cfg}")
                    
            history["iteration"].append(it)
            history["gbest_score"].append(float(gbest_score))
            history["gbest_config"].append(gbest_config)
            history["particle_positions"].append(iter_positions)
            
            # Update Kecepatan & Posisi Partikel
            for i in range(self.num_particles):
                r1 = np.random.rand(dim)
                r2 = np.random.rand(dim)
                
                cognitive = self.c1 * r1 * (pbest_pos[i] - pos[i])
                social = self.c2 * r2 * (gbest_pos - pos[i])
                vel[i] = self.w * vel[i] + cognitive + social
                
                # Batasi kecepatan max 20% rentang bound
                max_vel = 0.25 * (self.bounds_max - self.bounds_min)
                vel[i] = np.clip(vel[i], -max_vel, max_vel)
                
                # Update posisi dengan batasan bounds
                pos[i] = np.clip(pos[i] + vel[i], self.bounds_min, self.bounds_max)
                
        elapsed = time.time() - start_time
        print("\n" + "=" * 50)
        print(" HASIL OPTIMASI PSO SELESAI")
        print("=" * 50)
        print(f" Waktu Komputasi : {elapsed:.2f} detik")
        print(f" Skor gbest F1   : {gbest_score * 100:.2f}%")
        print(f" Konfigurasi gbest: {gbest_config}")
        print("=" * 50)
        
        return gbest_config, float(gbest_score), history, elapsed

# ---------------------------------------------------------------------------
# 4. Pelatihan Penuh Model (12 Epoch) & Evaluasi pada Isolated Test Set
# ---------------------------------------------------------------------------
def train_full_model(model_name, num_features, config, tr_loader, vl_loader, ts_loader, activity_names, save_path, epochs=12):
    print(f"\n🚀 Pelatihan Penuh {model_name} ({epochs} Epoch)...")
    print(f"   Fitur: {num_features} | Config: {config}")
    
    model = ConfigurableCNNLSTM(
        num_features=num_features,
        num_classes=len(activity_names),
        cnn_filters=config["cnn_filters"],
        kernel_size=config["kernel_size"],
        lstm_units=config["lstm_units"],
        dropout_rate=config["dropout_rate"]
    ).to(DEVICE)
    
    criterion = nn.CrossEntropyLoss()
    optimizer = optim.Adam(model.parameters(), lr=config["learning_rate"])
    
    best_val_f1 = 0.0
    history = {"train_loss": [], "val_loss": [], "train_acc": [], "val_acc": []}
    start_time = time.time()
    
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
        
        print(f"  Epoch [{epoch:02d}/{epochs:02d}] "
              f"Train Loss: {tr_loss:.4f} | Train Acc: {tr_acc*100:.2f}% || "
              f"Val Loss: {vl_loss:.4f} | Val Acc: {vl_acc*100:.2f}% | Val F1: {vl_f1*100:.2f}%")
        
        if vl_f1 > best_val_f1:
            best_val_f1 = vl_f1
            torch.save({
                "model_state_dict": model.state_dict(),
                "num_features": int(num_features),
                "num_classes": len(activity_names),
                "config": config,
                "best_val_f1": float(best_val_f1),
                "activity_names": [str(a) for a in activity_names]
            }, save_path)
            
    train_time = time.time() - start_time
    print(f"   Checkpoint model terbaik disimpan di: {save_path}")
    
    # Evaluasi pada Isolated Test Set (Bebas Leakage)
    checkpoint = torch.load(save_path, map_location=DEVICE, weights_only=False)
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
    
    print(f"   📊 Hasil Test {model_name}: Acc = {test_acc*100:.2f}% | F1 = {test_f1*100:.2f}% | Loss = {test_loss:.4f}")
    
    return {
        "model_name": model_name,
        "num_features": int(num_features),
        "config": config,
        "accuracy": float(test_acc),
        "precision": float(test_prec),
        "recall": float(test_rec),
        "f1_score": float(test_f1),
        "loss": float(test_loss),
        "train_time_seconds": float(train_time),
        "confusion_matrix": cm.tolist(),
        "history": history
    }, cm

# ---------------------------------------------------------------------------
# 5. Visualisasi & Plotting Hasil Minggu 14
# ---------------------------------------------------------------------------
def generate_w14_plots(pso_history, model_a_data, model_b_data, model_c_data, model_d_data, cm_c, cm_d, activity_names):
    # 1. Kurva Konvergensi gbest PSO
    fig, ax = plt.subplots(figsize=(7, 4))
    iters = pso_history["iteration"]
    gbests = [s * 100 for s in pso_history["gbest_score"]]
    ax.plot(iters, gbests, marker='s', color="#1F4E79", linewidth=2.2, label="gbest Fitness (Val F1)")
    ax.set_title("Kurva Konvergensi Global Best (gbest) PSO", fontsize=12, fontweight="bold")
    ax.set_xlabel("Iterasi Swarm", fontsize=10)
    ax.set_ylabel("Validation Macro F1 (%)", fontsize=10)
    ax.grid(True, linestyle="--", alpha=0.6)
    ax.legend(loc="lower right")
    plt.tight_layout()
    pso_conv_path = os.path.join(PLOTS_DIR, "pso_convergence_gbest.png")
    plt.savefig(pso_conv_path, dpi=300)
    plt.close()
    print(f"[INFO] Plot konvergensi PSO disimpan di: {pso_conv_path}")

    # 2. Distribusi & Trajektori Partikel di Ruang Hyperparameter
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(12, 4.5))
    colors = plt.cm.viridis(np.linspace(0, 1, len(pso_history["iteration"])))
    
    for it_idx, it_data in enumerate(pso_history["particle_positions"]):
        f_vals = [p["config"]["cnn_filters"] for p in it_data]
        l_vals = [p["config"]["lstm_units"] for p in it_data]
        lr_vals = [p["config"]["learning_rate"] * 1000 for p in it_data] # scale ke 10^-3
        dr_vals = [p["config"]["dropout_rate"] for p in it_data]
        
        ax1.scatter(f_vals, l_vals, color=colors[it_idx], s=70, alpha=0.8, label=f"Iterasi {it_idx+1}")
        ax2.scatter(dr_vals, lr_vals, color=colors[it_idx], s=70, alpha=0.8, label=f"Iterasi {it_idx+1}")
        
    ax1.set_title("Eksplorasi Ruang: CNN Filters vs LSTM Units", fontweight="bold")
    ax1.set_xlabel("CNN Filters")
    ax1.set_ylabel("LSTM Units")
    ax1.grid(True, linestyle="--", alpha=0.5)
    ax1.legend()
    
    ax2.set_title("Eksplorasi Ruang: Dropout Rate vs Learning Rate", fontweight="bold")
    ax2.set_xlabel("Dropout Rate")
    ax2.set_ylabel("Learning Rate (x10^-3)")
    ax2.grid(True, linestyle="--", alpha=0.5)
    ax2.legend()
    
    plt.tight_layout()
    traj_path = os.path.join(PLOTS_DIR, "pso_particle_trajectories.png")
    plt.savefig(traj_path, dpi=300)
    plt.close()
    print(f"[INFO] Plot trajektori partikel disimpan di: {traj_path}")

    # 3. Bar Chart Komparasi 4 Model (Model A vs B vs C vs D)
    fig, ax = plt.subplots(figsize=(9, 5))
    model_labels = ["Model A\n(Baseline)", "Model B\n(GA + NN)", "Model C\n(PSO + NN)", "Model D\n(GA+PSO+NN)"]
    accs = [model_a_data["accuracy"]*100, model_b_data["accuracy"]*100, model_c_data["accuracy"]*100, model_d_data["accuracy"]*100]
    f1s = [model_a_data["f1_score"]*100, model_b_data["f1_score"]*100, model_c_data["f1_score"]*100, model_d_data["f1_score"]*100]
    
    x = np.arange(len(model_labels))
    w = 0.35
    b1 = ax.bar(x - w/2, accs, w, label="Test Accuracy (%)", color="#1F4E79")
    b2 = ax.bar(x + w/2, f1s, w, label="Macro F1-Score (%)", color="#28A745")
    
    ax.set_xticks(x)
    ax.set_xticklabels(model_labels, fontsize=10, fontweight="bold")
    ax.set_ylabel("Performa (%)", fontsize=10)
    ax.set_ylim(75, 100)
    ax.set_title("Komparasi Empiris 4 Model Eksperimen (Ablation Study Minggu 14)", fontsize=12, fontweight="bold")
    ax.legend(loc="lower right")
    ax.grid(axis='y', linestyle='--', alpha=0.6)
    
    for bar in b1:
        yval = bar.get_height()
        ax.text(bar.get_x() + bar.get_width()/2.0, yval + 0.4, f"{yval:.1f}%", ha='center', va='bottom', fontsize=8.5, fontweight='bold')
    for bar in b2:
        yval = bar.get_height()
        ax.text(bar.get_x() + bar.get_width()/2.0, yval + 0.4, f"{yval:.1f}%", ha='center', va='bottom', fontsize=8.5, fontweight='bold')
        
    plt.tight_layout()
    comp_path = os.path.join(PLOTS_DIR, "four_models_comparison_bar.png")
    plt.savefig(comp_path, dpi=300)
    plt.close()
    print(f"[INFO] Plot komparasi 4 model disimpan di: {comp_path}")

    # 4. Confusion Matrix Model C
    fig, ax = plt.subplots(figsize=(7, 5.5))
    im = ax.imshow(cm_c, cmap=plt.cm.Blues)
    ax.figure.colorbar(im, ax=ax)
    ax.set(xticks=np.arange(6), yticks=np.arange(6), xticklabels=activity_names, yticklabels=activity_names,
           title="Confusion Matrix - Model C (PSO + CNN-LSTM)", ylabel="True Label", xlabel="Predicted Label")
    plt.setp(ax.get_xticklabels(), rotation=30, ha="right")
    thresh = cm_c.max() / 2.0
    for i in range(6):
        for j in range(6):
            ax.text(j, i, format(cm_c[i, j], "d"), ha="center", va="center", color="white" if cm_c[i, j] > thresh else "black")
    plt.tight_layout()
    cm_c_path = os.path.join(PLOTS_DIR, "model_c_confusion_matrix.png")
    plt.savefig(cm_c_path, dpi=300)
    plt.close()

    # 5. Confusion Matrix Model D
    fig, ax = plt.subplots(figsize=(7, 5.5))
    im = ax.imshow(cm_d, cmap=plt.cm.Greens)
    ax.figure.colorbar(im, ax=ax)
    ax.set(xticks=np.arange(6), yticks=np.arange(6), xticklabels=activity_names, yticklabels=activity_names,
           title="Confusion Matrix - Model D (GA + PSO + CNN-LSTM)", ylabel="True Label", xlabel="Predicted Label")
    plt.setp(ax.get_xticklabels(), rotation=30, ha="right")
    thresh = cm_d.max() / 2.0
    for i in range(6):
        for j in range(6):
            ax.text(j, i, format(cm_d[i, j], "d"), ha="center", va="center", color="white" if cm_d[i, j] > thresh else "black")
    plt.tight_layout()
    cm_d_path = os.path.join(PLOTS_DIR, "model_d_confusion_matrix.png")
    plt.savefig(cm_d_path, dpi=300)
    plt.close()

    # 6. Kurva Pembelajaran Model D
    hist_d = model_d_data["history"]
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(11, 4))
    ax1.plot(hist_d["train_loss"], label="Train Loss", color="#1F4E79", marker='o')
    ax1.plot(hist_d["val_loss"], label="Val Loss", color="#E26D5C", marker='s')
    ax1.set_title("Loss Curve Model D (GA+PSO)", fontweight="bold")
    ax1.set_xlabel("Epoch")
    ax1.legend()
    ax1.grid(True, linestyle="--", alpha=0.6)
    
    ax2.plot([a*100 for a in hist_d["train_acc"]], label="Train Acc", color="#1F4E79", marker='o')
    ax2.plot([a*100 for a in hist_d["val_acc"]], label="Val Acc", color="#28A745", marker='s')
    ax2.set_title("Accuracy Curve Model D (GA+PSO)", fontweight="bold")
    ax2.set_xlabel("Epoch")
    ax2.set_ylabel("Akurasi (%)")
    ax2.legend()
    ax2.grid(True, linestyle="--", alpha=0.6)
    
    plt.tight_layout()
    curve_d_path = os.path.join(PLOTS_DIR, "model_d_training_curves.png")
    plt.savefig(curve_d_path, dpi=300)
    plt.close()

# ---------------------------------------------------------------------------
# 6. Eksekusi Utama Minggu 14
# ---------------------------------------------------------------------------
def main():
    print("=" * 70)
    print(" PIPELINE MINGGU 14: PSO TUNING & 4 MODEL EVALUATION (KELOMPOK 13)")
    print("=" * 70)
    
    # 1. Load Data Preprocessing Bebas Leakage
    data = np.load(DATA_PATH, allow_pickle=True)
    X_train = data["X_train"]
    y_train = data["y_train"] - 1 # 1..6 -> 0..5
    X_val = data["X_val"]
    y_val = data["y_val"] - 1
    X_test = data["X_test"]
    y_test = data["y_test"] - 1
    feature_names = [str(f) for f in data["feature_names"]]
    activity_names = [str(a) for a in data["activity_names"]]
    
    print(f"[INFO] Dataset UCI HAR: Train={X_train.shape[0]}, Val={X_val.shape[0]}, Test={X_test.shape[0]}")
    
    # 2. Load Hasil Minggu 12 (Model A) & Minggu 13 (Model B)
    with open(W12_METRICS_PATH, "r") as f:
        model_a_data = json.load(f)
        
    with open(W13_COMPARISON_PATH, "r") as f:
        w13_data = json.load(f)
        model_b_data = w13_data["model_b"]
        selected_indices = w13_data["selected_indices"]
        
    print(f"[INFO] Model A (Baseline): Acc = {model_a_data['accuracy']*100:.2f}%, F1 = {model_a_data['f1_score']*100:.2f}%")
    print(f"[INFO] Model B (GA+NN)   : Acc = {model_b_data['accuracy']*100:.2f}%, F1 = {model_b_data['f1_score']*100:.2f}% (Fitur: {len(selected_indices)})")
    
    # Data Loader Full Features (561 Fitur)
    tr_ld_full = DataLoader(TensorDataset(torch.tensor(X_train, dtype=torch.float32), torch.tensor(y_train, dtype=torch.long)), batch_size=64, shuffle=True)
    vl_ld_full = DataLoader(TensorDataset(torch.tensor(X_val, dtype=torch.float32), torch.tensor(y_val, dtype=torch.long)), batch_size=64, shuffle=False)
    ts_ld_full = DataLoader(TensorDataset(torch.tensor(X_test, dtype=torch.float32), torch.tensor(y_test, dtype=torch.long)), batch_size=64, shuffle=False)
    
    # Data Loader GA Selected Features (250 Fitur)
    X_tr_ga = X_train[:, selected_indices]
    X_vl_ga = X_val[:, selected_indices]
    X_ts_ga = X_test[:, selected_indices]
    
    tr_ld_ga = DataLoader(TensorDataset(torch.tensor(X_tr_ga, dtype=torch.float32), torch.tensor(y_train, dtype=torch.long)), batch_size=64, shuffle=True)
    vl_ld_ga = DataLoader(TensorDataset(torch.tensor(X_vl_ga, dtype=torch.float32), torch.tensor(y_val, dtype=torch.long)), batch_size=64, shuffle=False)
    ts_ld_ga = DataLoader(TensorDataset(torch.tensor(X_ts_ga, dtype=torch.float32), torch.tensor(y_test, dtype=torch.long)), batch_size=64, shuffle=False)
    
    # 3. Jalankan PSO untuk Mencari Hyperparameter Terbaik pada Arsitektur CNN-LSTM
    pso = ParticleSwarmOptimizer(
        num_features=561,
        num_classes=len(activity_names),
        num_particles=6,
        iterations=5,
        w=0.6,
        c1=1.5,
        c2=1.7,
        seed=42
    )
    gbest_config, gbest_score, pso_history, pso_elapsed = pso.optimize(tr_ld_full, vl_ld_full)
    
    # Simpan Log Hasil PSO
    pso_summary = {
        "gbest_config": gbest_config,
        "gbest_val_f1": gbest_score,
        "elapsed_seconds": pso_elapsed,
        "search_space": {
            "cnn_filters": [32, 112],
            "kernel_size": [3, 5, 7],
            "lstm_units": [32, 112],
            "dropout_rate": [0.10, 0.45],
            "learning_rate": [0.0005, 0.0040]
        },
        "history": pso_history
    }
    with open(PSO_RESULTS_PATH, "w") as f:
        json.dump(pso_summary, f, indent=4)
    print(f"[INFO] Log pencarian PSO disimpan di: {PSO_RESULTS_PATH}")
    
    # 4. Pelatihan Penuh Model C: PSO + CNN-LSTM (561 Fitur + Config PSO)
    model_c_data, cm_c = train_full_model(
        model_name="Model C (PSO + CNN-LSTM)",
        num_features=561,
        config=gbest_config,
        tr_loader=tr_ld_full,
        vl_loader=vl_ld_full,
        ts_loader=ts_ld_full,
        activity_names=activity_names,
        save_path=MODEL_C_SAVE_PATH,
        epochs=12
    )
    
    # 5. Pelatihan Penuh Model D: GA + PSO + CNN-LSTM (250 Fitur GA + Config PSO)
    model_d_data, cm_d = train_full_model(
        model_name="Model D (GA + PSO + CNN-LSTM)",
        num_features=len(selected_indices),
        config=gbest_config,
        tr_loader=tr_ld_ga,
        vl_loader=vl_ld_ga,
        ts_loader=ts_ld_ga,
        activity_names=activity_names,
        save_path=MODEL_D_SAVE_PATH,
        epochs=12
    )
    
    # 6. Generate Semua Plot Visualisasi
    generate_w14_plots(
        pso_history, model_a_data, model_b_data, model_c_data, model_d_data, cm_c, cm_d, activity_names
    )
    
    # 7. Simpan Rekapitulasi Perbandingan 4 Model (Ablation Study)
    comparison_w14 = {
        "model_a": {
            "name": "Model A (Baseline CNN-LSTM)",
            "features_used": 561,
            "feature_selection": "Tidak (Semua Fitur)",
            "hyperparameter_optimization": "Tidak (Default)",
            "config": {"cnn_filters": 64, "kernel_size": 5, "lstm_units": 64, "dropout_rate": 0.3, "learning_rate": 0.001},
            "accuracy": model_a_data["accuracy"],
            "precision": model_a_data["precision"],
            "recall": model_a_data["recall"],
            "f1_score": model_a_data["f1_score"],
            "loss": model_a_data.get("loss", 0.3011)
        },
        "model_b": {
            "name": "Model B (GA + CNN-LSTM)",
            "features_used": int(model_b_data["num_features"]),
            "feature_selection": "Ya (Genetic Algorithm)",
            "hyperparameter_optimization": "Tidak (Default)",
            "config": {"cnn_filters": 64, "kernel_size": 5, "lstm_units": 64, "dropout_rate": 0.3, "learning_rate": 0.001},
            "accuracy": model_b_data["accuracy"],
            "precision": model_b_data["precision"],
            "recall": model_b_data["recall"],
            "f1_score": model_b_data["f1_score"],
            "loss": model_b_data.get("loss", 0.3800),
            "reduction_pct": model_b_data.get("reduction_pct", 55.4)
        },
        "model_c": {
            "name": "Model C (PSO + CNN-LSTM)",
            "features_used": 561,
            "feature_selection": "Tidak (Semua Fitur)",
            "hyperparameter_optimization": "Ya (Particle Swarm Optimization)",
            "config": gbest_config,
            "accuracy": model_c_data["accuracy"],
            "precision": model_c_data["precision"],
            "recall": model_c_data["recall"],
            "f1_score": model_c_data["f1_score"],
            "loss": model_c_data["loss"],
            "train_time_seconds": model_c_data["train_time_seconds"]
        },
        "model_d": {
            "name": "Model D (GA + PSO + CNN-LSTM)",
            "features_used": int(len(selected_indices)),
            "feature_selection": "Ya (Genetic Algorithm)",
            "hyperparameter_optimization": "Ya (Particle Swarm Optimization)",
            "config": gbest_config,
            "accuracy": model_d_data["accuracy"],
            "precision": model_d_data["precision"],
            "recall": model_d_data["recall"],
            "f1_score": model_d_data["f1_score"],
            "loss": model_d_data["loss"],
            "reduction_pct": float((1.0 - len(selected_indices)/561)*100),
            "train_time_seconds": model_d_data["train_time_seconds"]
        },
        "selected_indices": selected_indices
    }
    
    with open(COMPARISON_PATH, "w") as f:
        json.dump(comparison_w14, f, indent=4)
        
    print(f"\n[INFO] Tabel komparasi 4 model disimpan di: {COMPARISON_PATH}")
    print("\n" + "=" * 70)
    print(" TABEL ABLATION STUDY 4 MODEL PEMBANDING (MINGGU 14)")
    print("=" * 70)
    print(f" Model A (Baseline) : 561 Fitur | Default   -> Test Acc: {model_a_data['accuracy']*100:.2f}% | F1: {model_a_data['f1_score']*100:.2f}%")
    print(f" Model B (GA + NN)  : {len(selected_indices)} Fitur | Default   -> Test Acc: {model_b_data['accuracy']*100:.2f}% | F1: {model_b_data['f1_score']*100:.2f}%")
    print(f" Model C (PSO + NN) : 561 Fitur | Optimal   -> Test Acc: {model_c_data['accuracy']*100:.2f}% | F1: {model_c_data['f1_score']*100:.2f}%")
    print(f" Model D (GA+PSO+NN): {len(selected_indices)} Fitur | Optimal   -> Test Acc: {model_d_data['accuracy']*100:.2f}% | F1: {model_d_data['f1_score']*100:.2f}%")
    print("=" * 70)
    print("[SUKSES] Seluruh eksperimen Minggu 14 selesai!")

if __name__ == "__main__":
    main()
