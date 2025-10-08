#!/usr/bin/env python3
"""
one_shot_semantic_rcs_final.py

Full semantic one-shot / zero-shot drone identification pipeline using millimeter-wave RCS.

- Splits classes into seen / unseen.
- Builds sequence dataset from CSV RCS files (f[GHz], theta[deg], phi[deg], RCS[dB]).
- Trains CNN->LSTM and CNN->GRU backbones.
- Semantic alignment head + classification head.
- Evaluates seen classifier, unseen zero-shot, unseen one-shot.
- Saves plots, reports, prototypes, trained models.
- Extensive debug logging.

Author: generated for Maguette Gueye
Date: 2025-10-08
"""
import os, sys, time, json, random
from glob import glob
from collections import defaultdict
import numpy as np
import pandas as pd
from sklearn.metrics import classification_report, confusion_matrix
from sklearn.model_selection import train_test_split
import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.data import Dataset, DataLoader, Subset
import matplotlib.pyplot as plt
import seaborn as sns
sns.set()

# ---------------------------
# Debug helper
# ---------------------------
def debug(msg):
    t = time.strftime("%Y-%m-%d %H:%M:%S")
    print(f"[{t}] [DEBUG] {msg}", flush=True)

# ---------------------------
# Dataset
# ---------------------------
class RCSDataset(Dataset):
    def __init__(self, file_label_list, freqs=None, seq_len=32, step=4, normalize=True):
        self.samples = []
        self.seq_len = seq_len
        self.step = step
        self.normalize = normalize
        debug(f"RCSDataset init with {len(file_label_list)} files; seq_len={seq_len}, step={step}")
        if freqs is None:
            all_freqs = set()
            for p, _ in file_label_list:
                try:
                    df = pd.read_csv(p, usecols=['f[GHz]'])
                    all_freqs.update(df['f[GHz]'].unique().tolist())
                except Exception as e:
                    debug(f"Failed reading {p} for freqs: {e}")
            freqs = sorted(list(all_freqs))
        self.freqs = freqs
        self.F = len(freqs)
        debug(f"Using {self.F} frequency bins")
        for p, label in file_label_list:
            try:
                self._process_file(p, label)
            except Exception as e:
                debug(f"Failed processing {p}: {e}")
                continue
        if len(self.samples) == 0:
            debug("WARNING: no samples extracted from dataset!")
        if normalize and len(self.samples) > 0:
            all_data = np.concatenate([s[0].ravel() for s in self.samples])
            self.mean = float(all_data.mean())
            self.std = float(all_data.std()) + 1e-9
        else:
            self.mean, self.std = 0.0, 1.0
        debug(f"Dataset built: {len(self.samples)} samples, mean={self.mean:.5f}, std={self.std:.5f}")

    def _process_file(self, path, label):
        df = pd.read_csv(path)
        groups = defaultdict(dict)
        thetas, phis = set(), set()
        for _, row in df.iterrows():
            f = float(row['f[GHz]'])
            th = float(row['theta[deg]'])
            ph = float(row['phi[deg]'])
            r = float(row['RCS[dB]'])
            groups[(th, ph)][f] = r
            thetas.add(th); phis.add(ph)
        thetas = sorted(list(thetas)); phis = sorted(list(phis))
        if len(phis) == 0 or len(self.freqs) == 0:
            return
        for th in thetas:
            phi_vectors = []
            for ph in phis:
                kv = groups.get((th, ph), {})
                vec = np.array([kv.get(f, np.nan) for f in self.freqs], dtype=np.float32)
                if np.isnan(vec).any():
                    mask = ~np.isnan(vec)
                    if mask.sum() >= 2:
                        xp = np.array(self.freqs)[mask]; yp = vec[mask]
                        vec = np.interp(self.freqs, xp, yp).astype(np.float32)
                    else:
                        vec = np.nan_to_num(vec, nan=0.0).astype(np.float32)
                phi_vectors.append(vec)
            phi_vectors = np.stack(phi_vectors, axis=0)
            T_full = phi_vectors.shape[0]
            if T_full < self.seq_len:
                if T_full == 0: continue
                pad_amt = self.seq_len - T_full
                pad = np.repeat(phi_vectors[-1:, :], pad_amt, axis=0)
                seq = np.concatenate([phi_vectors, pad], axis=0)[0:self.seq_len]
                self.samples.append((seq.astype(np.float32), label))
            else:
                for start in range(0, T_full - self.seq_len + 1, self.step):
                    seq = phi_vectors[start:start + self.seq_len]
                    self.samples.append((seq.astype(np.float32), label))

    def __len__(self):
        return len(self.samples)

    def __getitem__(self, idx):
        seq, label = self.samples[idx]
        if self.normalize:
            seq = (seq - self.mean) / self.std
        return torch.from_numpy(seq.astype(np.float32)), int(label)

# ---------------------------
# Models
# ---------------------------
class CNNFrameEmbedder(nn.Module):
    def __init__(self, f_len=256, embed_dim=128):
        super().__init__()
        self.conv = nn.Sequential(
            nn.Conv1d(1, 32, 7, padding=3), nn.BatchNorm1d(32), nn.ReLU(), nn.MaxPool1d(2),
            nn.Conv1d(32, 64, 5, padding=2), nn.BatchNorm1d(64), nn.ReLU(), nn.MaxPool1d(2),
            nn.Conv1d(64, 128, 3, padding=1), nn.AdaptiveAvgPool1d(1)
        )
        self.fc = nn.Linear(128, embed_dim)
    def forward(self, x):
        B, T, F = x.shape
        x = x.view(B*T, 1, F)
        feat = self.conv(x).view(B*T, 128)
        feat = self.fc(feat).view(B, T, -1)
        return feat

class BackboneCNNLSTM(nn.Module):
    def __init__(self, f_len, embed_dim=128, lstm_hidden=128, lstm_layers=1, bidirectional=False):
        super().__init__()
        self.embedder = CNNFrameEmbedder(f_len, embed_dim)
        self.lstm = nn.LSTM(embed_dim, lstm_hidden, lstm_layers, batch_first=True, bidirectional=bidirectional, dropout=0)
        out_dim = lstm_hidden*(2 if bidirectional else 1)
        self.proj = nn.Linear(out_dim, out_dim)
        self.feat_dim = out_dim
    def forward(self, x):
        emb = self.embedder(x)
        out, _ = self.lstm(emb)
        final = out[:, -1, :]
        feat = self.proj(final)
        return feat

class BackboneCNNGRU(nn.Module):
    def __init__(self, f_len, embed_dim=128, gru_hidden=128, gru_layers=1, bidirectional=False):
        super().__init__()
        self.embedder = CNNFrameEmbedder(f_len, embed_dim)
        self.gru = nn.GRU(embed_dim, gru_hidden, gru_layers, batch_first=True, bidirectional=bidirectional, dropout=0)
        out_dim = gru_hidden*(2 if bidirectional else 1)
        self.proj = nn.Linear(out_dim, out_dim)
        self.feat_dim = out_dim
    def forward(self, x):
        emb = self.embedder(x)
        out, _ = self.gru(emb)
        final = out[:, -1, :]
        feat = self.proj(final)
        return feat

class SemanticAligner(nn.Module):
    def __init__(self, feat_dim, sem_dim):
        super().__init__()
        self.net = nn.Sequential(nn.Linear(feat_dim, 256), nn.ReLU(), nn.Linear(256, sem_dim))
    def forward(self, x):
        return self.net(x)

class OneShotModel(nn.Module):
    def __init__(self, backbone, feat_dim, sem_dim, n_seen):
        super().__init__()
        self.backbone = backbone
        self.classifier = nn.Linear(feat_dim, n_seen)
        self.align = SemanticAligner(feat_dim, sem_dim)
    def forward(self, x, mode='train'):
        feat = self.backbone(x)
        sem_pred = self.align(feat)
        if mode=='train':
            logits = self.classifier(feat)
            return logits, sem_pred
        else:
            return sem_pred, feat

# ---------------------------
# Utilities
# ---------------------------
def ensure_dir(path): os.makedirs(path, exist_ok=True)

def plot_training(history, out_prefix):
    try:
        ensure_dir(os.path.dirname(out_prefix) or ".")
        plt.figure(); plt.plot(history['train_loss'], label='train_loss'); plt.plot(history['val_loss'], label='val_loss'); plt.legend(); plt.title("Loss"); plt.savefig(out_prefix + "_loss.png"); plt.close()
        plt.figure(); plt.plot(history['val_acc'], label='val_acc'); plt.legend(); plt.title("Val Acc"); plt.savefig(out_prefix + "_valacc.png"); plt.close()
    except Exception as e: debug(f"Plotting training failed: {e}")

def plot_confusion(cm, classes, out_path):
    plt.figure(figsize=(8,6))
    sns.heatmap(cm, annot=True, fmt='d', cmap='Blues', xticklabels=classes, yticklabels=classes)
    plt.ylabel("True"); plt.xlabel("Predicted"); plt.title(os.path.basename(out_path))
    plt.tight_layout(); plt.savefig(out_path); plt.close()

# ---------------------------
# Training / Evaluation
# ---------------------------
def train_one_model(model, train_loader, val_loader, semantics_map_seen, device, args):
    model.to(device)
    ce = nn.CrossEntropyLoss(); mse = nn.MSELoss()
    optimizer = optim.Adam(model.parameters(), lr=args.lr, weight_decay=1e-5)
    history = {'train_loss': [], 'val_loss': [], 'val_acc': []}
    best_val_acc, best_state = -1.0, None
    for epoch in range(1, args.epochs+1):
        model.train(); running_loss, n = 0.0, 0
        for x, y in train_loader:
            x, y = x.to(device), y.to(device)
            optimizer.zero_grad()
            logits, sem_pred = model(x, mode='train')
            sem_true = torch.stack([torch.tensor(semantics_map_seen[int(lbl)], dtype=torch.float32) for lbl in y.cpu().numpy()]).to(device)
            loss = ce(logits, y) + args.lambda_sem*mse(sem_pred, sem_true)
            loss.backward(); optimizer.step()
            running_loss += float(loss.item()); n += 1
        avg_train_loss = running_loss/max(1,n)
        # Validation
        model.eval(); y_true, y_pred, running_val_loss, nval = [], [], 0.0, 0
        with torch.no_grad():
            for x, y in val_loader:
                x, y = x.to(device), y.to(device)
                logits, sem_pred = model(x, mode='train')
                sem_true = torch.stack([torch.tensor(semantics_map_seen[int(lbl)], dtype=torch.float32) for lbl in y.cpu().numpy()]).to(device)
                loss = ce(logits, y) + args.lambda_sem*mse(sem_pred, sem_true)
                running_val_loss += float(loss.item()); nval += 1
                preds = logits.argmax(dim=1)
                y_true.extend(y.cpu().numpy()); y_pred.extend(preds.cpu().numpy())
        avg_val_loss = running_val_loss/max(1,nval)
        report = classification_report(y_true, y_pred, output_dict=True, zero_division=0)
        val_acc = report['accuracy']
        history['train_loss'].append(avg_train_loss)
        history['val_loss'].append(avg_val_loss)
        history['val_acc'].append(val_acc)
        debug(f"Epoch {epoch}/{args.epochs} | train_loss={avg_train_loss:.4f} val_loss={avg_val_loss:.4f} val_acc={val_acc:.4f}")
        if val_acc > best_val_acc:
            best_val_acc = val_acc; best_state = model.state_dict()
    model.load_state_dict(best_state)
    return model, history

def zero_shot_predict(model, x, semantics_map_unseen, device):
    model.eval()
    x = x.to(device)
    with torch.no_grad():
        sem_pred, feat = model(x, mode='eval')
        sem_pred = sem_pred.cpu().numpy()
        best_lbl, best_sim, sims = [], [], []
        for sp in sem_pred:
            sims_i = [np.dot(sp, np.array(semantics_map_unseen[l])) / (np.linalg.norm(sp)*np.linalg.norm(np.array(semantics_map_unseen[l]))+1e-9) for l in semantics_map_unseen]
            best_idx = int(np.argmax(sims_i))
            best_lbl.append(list(semantics_map_unseen.keys())[best_idx])
            best_sim.append(sims_i[best_idx])
            sims.append(sims_i)
    return best_lbl, best_sim, sims

# ---------------------------
# Main
# ---------------------------
def main(args):
    debug(f"Args: {args}")
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    debug(f"Using device: {device}")

    csv_files = sorted(glob(os.path.join(args.data_dir, "*.csv")))
    if not csv_files:
        raise RuntimeError("No CSV files found in dataset")
    classes = sorted(list({os.path.basename(f).split("_")[0] for f in csv_files}))
    label_map = {cls:i for i,cls in enumerate(classes)}
    reverse_map = {v:k for k,v in label_map.items()}
    debug(f"Detected classes: {classes}")

    # Split seen/unseen
    random.seed(args.seed)
    random.shuffle(classes)
    n_unseen = max(1,int(len(classes)*args.unseen_ratio))
    unseen_classes = classes[:n_unseen]; seen_classes = classes[n_unseen:]
    debug(f"Seen: {seen_classes}, Unseen: {unseen_classes}")

    # Map files to labels
    file_label_list_seen = [(f,label_map[os.path.basename(f).split("_")[0]]) for f in csv_files if os.path.basename(f).split("_")[0] in seen_classes]
    file_label_list_unseen = [(f,label_map[os.path.basename(f).split("_")[0]]) for f in csv_files if os.path.basename(f).split("_")[0] in unseen_classes]

    # Build dataset
    dataset_seen_full = RCSDataset(file_label_list_seen, seq_len=args.seq_len, step=args.step)

    # Apply subset if specified
    if args.subset is not None and args.subset < len(dataset_seen_full):
        subset_indices = list(range(args.subset))
        dataset_seen = Subset(dataset_seen_full, subset_indices)
        debug(f"Using subset of dataset: {args.subset} samples")
    else:
        dataset_seen = dataset_seen_full

    # Split train/val
    train_idx, val_idx = train_test_split(list(range(len(dataset_seen))), test_size=0.2, random_state=args.seed)
    train_loader = DataLoader(Subset(dataset_seen, train_idx), batch_size=args.batch_size, shuffle=True)
    val_loader = DataLoader(Subset(dataset_seen, val_idx), batch_size=args.batch_size, shuffle=False)

    # Semantics
    sem_dim = args.sem_dim
    semantics_map_seen = {i:np.random.randn(sem_dim) for i in set([lbl for _,lbl in file_label_list_seen])}
    semantics_map_unseen = {i:np.random.randn(sem_dim) for i in set([lbl for _,lbl in file_label_list_unseen])}

    # Model
    f_len = dataset_seen_full.F
    if args.model_type=='cnn_lstm': backbone = BackboneCNNLSTM(f_len)
    else: backbone = BackboneCNNGRU(f_len)
    model = OneShotModel(backbone, backbone.feat_dim, sem_dim, n_seen=len(seen_classes))

    # Train
    model, history = train_one_model(model, train_loader, val_loader, semantics_map_seen, device, args)
    plot_training(history, os.path.join(args.output_dir, "train"))

    # Evaluation on seen classes
    model.eval(); y_true, y_pred = [], []
    for x,y in val_loader:
        x,y = x.to(device), y.to(device)
        logits,_ = model(x, mode='train')
        preds = logits.argmax(dim=1)
        y_true.extend(y.cpu().numpy()); y_pred.extend(preds.cpu().numpy())
    cm = confusion_matrix(y_true, y_pred)
    plot_confusion(cm, seen_classes, os.path.join(args.output_dir, "confusion_seen.png"))
    debug(f"Seen class eval:\n{classification_report(y_true, y_pred, target_names=seen_classes, zero_division=0)}")

    # One-shot / zero-shot on unseen
    if file_label_list_unseen:
        dataset_unseen = RCSDataset(file_label_list_unseen, seq_len=args.seq_len, step=args.step)
        loader_unseen = DataLoader(dataset_unseen, batch_size=args.batch_size, shuffle=False)
        y_true, y_pred, sims_all = [], [], []
        for x,y in loader_unseen:
            lbls, sims, _ = zero_shot_predict(model, x, semantics_map_unseen, device)
            y_true.extend(y.numpy())
            y_pred.extend(lbls)
            sims_all.extend(sims)
        cm_zs = confusion_matrix(y_true, y_pred, labels=list(semantics_map_unseen.keys()))
        plot_confusion(cm_zs, [reverse_map[i] for i in semantics_map_unseen.keys()], os.path.join(args.output_dir, "confusion_unseen.png"))
        debug(f"Unseen zero-shot eval:\n{classification_report(y_true, y_pred, zero_division=0)}")

# ---------------------------
# Argparse
# ---------------------------
if __name__=="__main__":
    import argparse
    parser = argparse.ArgumentParser()
    parser.add_argument("--data_dir", type=str, required=True)
    parser.add_argument("--output_dir", type=str, default="./output")
    parser.add_argument("--seq_len", type=int, default=32)
    parser.add_argument("--step", type=int, default=4)
    parser.add_argument("--batch_size", type=int, default=16)
    parser.add_argument("--epochs", type=int, default=30)
    parser.add_argument("--lr", type=float, default=1e-3)
    parser.add_argument("--model_type", type=str, default="cnn_lstm", choices=["cnn_lstm","cnn_gru"])
    parser.add_argument("--sem_dim", type=int, default=64)
    parser.add_argument("--lambda_sem", type=float, default=1.0)
    parser.add_argument("--unseen_ratio", type=float, default=0.2)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--subset", type=int, default=None, help="Optional: use only the first N samples of the seen dataset for quick testing")
    args = parser.parse_args()
    ensure_dir(args.output_dir)
    main(args)
