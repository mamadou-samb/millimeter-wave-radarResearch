#!/usr/bin/env python3
"""
benchmark_rcs.py

Benchmarking framework for Drone RCS classification.

Usage examples:
    python benchmark_rcs.py --data_dir "/path/to/Drone_RCS_Measurement_Dataset" \
        --epochs 30 --batch-size 16 --models CNN_LSTM Transformer GRU MLP \
        --ablation full cnn_only lstm_only

Notes:
 - Expects CSV files with columns: f[GHz], theta[deg], phi[deg], RCS[dB]
 - Groups by (theta,phi) and builds RCS vectors across frequency for each angle.
 - Builds sequences by sliding a window along phi (azimuth) for each theta.
"""
import os
import argparse
import json
import random
import time
from glob import glob
from collections import defaultdict, Counter
import numpy as np
import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.metrics import accuracy_score, f1_score, classification_report, confusion_matrix
import torch
import torch.nn as nn
from torch.utils.data import Dataset, DataLoader, Subset
from tqdm import tqdm
import matplotlib.pyplot as plt
import seaborn as sns
import torch.multiprocessing as mp

# -----------------------------
# CRITICAL FIX: Environment setup before ANY imports
# -----------------------------
os.environ['PYTORCH_ENABLE_MPS_FALLBACK'] = '1'
os.environ['OMP_NUM_THREADS'] = '1'
os.environ['MKL_NUM_THREADS'] = '1'
os.environ['OPENBLAS_NUM_THREADS'] = '1'
os.environ['MPS_DEVICE'] = 'cpu'  # Force CPU for MPS

# -----------------------------
# Helpers & Logging
# -----------------------------
def set_seed(seed=42):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    try:
        torch.cuda.manual_seed_all(seed)
    except Exception:
        pass

def stage(msg):
    print(f"\n========== [STAGE] {msg} ==========\n")

def debug(msg):
    print(f"[DEBUG] {msg}")

def ensure_dir(path):
    if not os.path.exists(path):
        os.makedirs(path, exist_ok=True)

# -----------------------------
# Dataset (with safety checks)
# -----------------------------
class RCSDataset(Dataset):
    def __init__(self, file_label_list, freqs=None, seq_len=32, step=4, normalize=True):
        self.samples = []
        self.seq_len, self.step, self.normalize = seq_len, step, normalize
        if freqs is None:
            all_freqs = set()
            for p, *_ in file_label_list:
                df = pd.read_csv(p, usecols=['f[GHz]'])
                all_freqs.update(df['f[GHz]'].unique().tolist())
            freqs = sorted(all_freqs)
        self.freqs = freqs
        self.F = len(freqs)
        debug(f"Using {self.F} frequency bins")

        for p, label in file_label_list:
            self._process_file(p, label)

        if normalize and len(self.samples) > 0:
            all_data = np.concatenate([s[0].ravel() for s in self.samples])
            self.mean, self.std = float(all_data.mean()), float(all_data.std()) + 1e-9
        else:
            self.mean, self.std = 0.0, 1.0
        debug(f"Dataset built: {len(self.samples)} samples, mean={self.mean:.3f}, std={self.std:.3f}")

    def _process_file(self, path, label):
        df = pd.read_csv(path)
        groups = defaultdict(dict)
        thetas, phis = set(), set()
        # Build a dict per (theta,phi) mapping frequency -> RCS
        for _, row in df.iterrows():
            f, th, ph, r = row['f[GHz]'], float(row['theta[deg]']), float(row['phi[deg]']), float(row['RCS[dB]'])
            groups[(th, ph)][f] = r
            thetas.add(th)
            phis.add(ph)
        thetas, phis = sorted(list(thetas)), sorted(list(phis))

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
                        vec = np.nan_to_num(vec, nan=np.nanmedian(vec))
                phi_vectors.append(vec)
            phi_vectors = np.stack(phi_vectors, axis=0)  # shape: (T_phi, F)
            T_full = phi_vectors.shape[0]
            # slide window along phi axis to create sequences
            for start in range(0, T_full - self.seq_len + 1, self.step):
                seq = phi_vectors[start:start + self.seq_len]  # (seq_len, F)
                self.samples.append((seq, label))

    def __len__(self):
        return len(self.samples)

    def __getitem__(self, idx):
        seq, label = self.samples[idx]
        if self.normalize:
            seq = (seq - self.mean) / self.std
        
        # CRITICAL FIX: Ensure data is contiguous and properly formatted
        seq = np.ascontiguousarray(seq.astype(np.float32))
        return torch.from_numpy(seq), torch.tensor(label, dtype=torch.long)

# -----------------------------
# Model components (with safety checks)
# -----------------------------
class CNNFrameEmbedder(nn.Module):
    """Per-frame 1D CNN that maps frequency vector -> embedding"""
    def __init__(self, f_len=256, embed_dim=128):
        super().__init__()
        self.conv = nn.Sequential(
            nn.Conv1d(1, 32, kernel_size=7, padding=3), nn.BatchNorm1d(32), nn.ReLU(), nn.MaxPool1d(2),
            nn.Conv1d(32, 64, kernel_size=5, padding=2), nn.BatchNorm1d(64), nn.ReLU(), nn.MaxPool1d(2),
            nn.Conv1d(64, 128, kernel_size=3, padding=1), nn.AdaptiveAvgPool1d(1),
        )
        self.fc = nn.Linear(128, embed_dim)

    def forward(self, x):
        # x: (B, T, F)
        B, T, F = x.shape
        x = x.view(B*T, 1, F)  # (B*T, 1, F)
        feat = self.conv(x).view(B*T, 128)  # (B*T, 128)
        feat = self.fc(feat).view(B, T, -1)  # (B, T, embed_dim)
        return feat

class MLPClassifier(nn.Module):
    def __init__(self, f_len, seq_len, hidden=256, n_classes=10):
        super().__init__()
        # Flatten sequence × freq to a vector
        in_dim = seq_len * f_len
        self.net = nn.Sequential(
            nn.Linear(in_dim, hidden), nn.ReLU(), nn.Dropout(0.3),
            nn.Linear(hidden, hidden//2), nn.ReLU(), nn.Dropout(0.3),
            nn.Linear(hidden//2, n_classes)
        )

    def forward(self, x):
        # x: (B, T, F)
        B = x.shape[0]
        x = x.view(B, -1)
        return self.net(x)

class CNNOnlyClassifier(nn.Module):
    def __init__(self, f_len, seq_len, embed_dim=128, n_classes=10):
        super().__init__()
        self.embedder = CNNFrameEmbedder(f_len=f_len, embed_dim=embed_dim)
        self.pool = nn.AdaptiveAvgPool1d(1)
        self.classifier = nn.Sequential(
            nn.Linear(embed_dim, 128), nn.ReLU(), nn.Dropout(0.3),
            nn.Linear(128, n_classes)
        )

    def forward(self, x):
        # x: (B, T, F) -> embed -> pool over T -> classify
        emb = self.embedder(x)  # (B, T, E)
        v = emb.mean(dim=1)     # (B, E) simple temporal avg pooling
        return self.classifier(v)

class LSTMOnlyClassifier(nn.Module):
    def __init__(self, f_len, seq_len, hidden=128, n_layers=2, n_classes=10, bidirectional=False):
        super().__init__()
        # We'll feed raw frequency vector per frame to LSTM (project first)
        self.proj = nn.Linear(f_len, hidden)
        self.lstm = nn.LSTM(hidden, hidden, num_layers=n_layers, batch_first=True,
                            bidirectional=bidirectional, dropout=0.2)
        out_dim = hidden * (2 if bidirectional else 1)
        self.classifier = nn.Sequential(nn.Linear(out_dim, 128), nn.ReLU(), nn.Dropout(0.3), nn.Linear(128, n_classes))

    def forward(self, x):
        # x: (B, T, F)
        x = self.proj(x)  # (B, T, hidden)
        out, _ = self.lstm(x)
        final = out[:, -1, :]
        return self.classifier(final)

class CNN_LSTM_Classifier(nn.Module):
    def __init__(self, f_len, embed_dim=128, lstm_hidden=128, lstm_layers=2, n_classes=10, bidirectional=False):
        super().__init__()
        self.embedder = CNNFrameEmbedder(f_len=f_len, embed_dim=embed_dim)
        self.lstm = nn.LSTM(embed_dim, lstm_hidden, lstm_layers, batch_first=True,
                            bidirectional=bidirectional, dropout=0.2)
        out_dim = lstm_hidden * (2 if bidirectional else 1)
        self.classifier = nn.Sequential(nn.Linear(out_dim, 128), nn.ReLU(), nn.Dropout(0.3), nn.Linear(128, n_classes))

    def forward(self, x):
        emb = self.embedder(x)
        out, _ = self.lstm(emb)
        final = out[:, -1, :]
        return self.classifier(final)

class GRUClassifier(nn.Module):
    def __init__(self, f_len, embed_dim=128, rnn_hidden=128, rnn_layers=2, n_classes=10, bidirectional=False):
        super().__init__()
        self.embedder = CNNFrameEmbedder(f_len=f_len, embed_dim=embed_dim)
        self.gru = nn.GRU(embed_dim, rnn_hidden, rnn_layers, batch_first=True,
                          bidirectional=bidirectional, dropout=0.2)
        out_dim = rnn_hidden * (2 if bidirectional else 1)
        self.classifier = nn.Sequential(nn.Linear(out_dim, 128), nn.ReLU(), nn.Dropout(0.3), nn.Linear(128, n_classes))

    def forward(self, x):
        emb = self.embedder(x)
        out, _ = self.gru(emb)
        final = out[:, -1, :]
        return self.classifier(final)

# Simple Positional Encoding (1D) for Transformer
class PositionalEncoding(nn.Module):
    def __init__(self, d_model, max_len=1024):
        super().__init__()
        pe = torch.zeros(max_len, d_model)
        position = torch.arange(0, max_len, dtype=torch.float32).unsqueeze(1)
        div_term = torch.exp(torch.arange(0, d_model, 2).float() * (-np.log(10000.0) / d_model))
        pe[:, 0::2] = torch.sin(position * div_term)
        if d_model % 2 == 1:
            # odd dim, pad
            pe[:, 1::2] = torch.cos(position * div_term[:-1])
        else:
            pe[:, 1::2] = torch.cos(position * div_term)
        pe = pe.unsqueeze(0)  # (1, max_len, d_model)
        self.register_buffer('pe', pe)

    def forward(self, x):
        # x: (B, T, D)
        T = x.size(1)
        return x + self.pe[:, :T, :]

class TransformerClassifier(nn.Module):
    def __init__(self, f_len, embed_dim=128, n_heads=4, n_layers=3, dim_feedforward=256, n_classes=10):
        super().__init__()
        self.embedder = CNNFrameEmbedder(f_len=f_len, embed_dim=embed_dim)
        self.pos = PositionalEncoding(embed_dim, max_len=1024)
        encoder_layer = nn.TransformerEncoderLayer(d_model=embed_dim, nhead=n_heads, dim_feedforward=dim_feedforward, batch_first=True)
        self.transformer = nn.TransformerEncoder(encoder_layer, num_layers=n_layers)
        self.classifier = nn.Sequential(nn.Linear(embed_dim, 128), nn.ReLU(), nn.Dropout(0.3), nn.Linear(128, n_classes))

    def forward(self, x):
        emb = self.embedder(x)  # (B, T, E)
        emb = self.pos(emb)
        out = self.transformer(emb)  # (B, T, E)
        pooled = out.mean(dim=1)     # (B, E)
        return self.classifier(pooled)

# Very simple TCN (not full-featured): causal conv stack
class TCNBlock(nn.Module):
    def __init__(self, in_ch, out_ch, kernel_size=3, dilation=1):
        super().__init__()
        padding = (kernel_size - 1) * dilation
        self.conv = nn.Conv1d(in_ch, out_ch, kernel_size, padding=padding, dilation=dilation)
        self.act = nn.ReLU()
        self.downsample = None
        if in_ch != out_ch:
            self.downsample = nn.Conv1d(in_ch, out_ch, 1)

    def forward(self, x):
        # x: (B, C, T)
        out = self.conv(x)
        if out.size(-1) > x.size(-1):
            # remove extra padding on the right to keep causal behavior
            out = out[:, :, :x.size(-1)]
        out = self.act(out)
        res = x if self.downsample is None else self.downsample(x)
        return out + res

class TCNClassifier(nn.Module):
    def __init__(self, f_len, seq_len, n_channels=[64, 128], kernel_size=3, n_classes=10):
        super().__init__()
        # We'll treat frequency embeddings as channels by projecting F -> C0, then TCN along temporal (T)
        self.proj = nn.Linear(f_len, n_channels[0])
        blocks = []
        in_ch = n_channels[0]
        for i, ch in enumerate(n_channels):
            dilation = 2 ** i
            blocks.append(TCNBlock(in_ch, ch, kernel_size=kernel_size, dilation=dilation))
            in_ch = ch
        self.net = nn.Sequential(*blocks)
        self.pool = nn.AdaptiveAvgPool1d(1)
        self.classifier = nn.Sequential(nn.Linear(in_ch, 128), nn.ReLU(), nn.Dropout(0.3), nn.Linear(128, n_classes))

    def forward(self, x):
        # x: (B, T, F) -> project F -> (B, T, C) -> transpose to (B, C, T)
        B, T, F = x.shape
        x = self.proj(x)  # (B, T, C)
        x = x.transpose(1, 2)  # (B, C, T)
        out = self.net(x)      # (B, C, T)
        pooled = self.pool(out).squeeze(-1)  # (B, C)
        return self.classifier(pooled)

# -----------------------------
# FIXED: Proper ablation models
# -----------------------------
class CNN_LSTM_CNNOnly(nn.Module):
    """CNN-LSTM with CNN component only (no LSTM)"""
    def __init__(self, f_len, embed_dim=128, n_classes=10):
        super().__init__()
        self.embedder = CNNFrameEmbedder(f_len=f_len, embed_dim=embed_dim)
        # Remove LSTM, use simple temporal pooling
        self.classifier = nn.Sequential(
            nn.Linear(embed_dim, 128), nn.ReLU(), nn.Dropout(0.3),
            nn.Linear(128, n_classes)
        )

    def forward(self, x):
        emb = self.embedder(x)  # (B, T, E)
        # Use mean pooling instead of LSTM
        pooled = emb.mean(dim=1)  # (B, E)
        return self.classifier(pooled)

class CNN_LSTM_LSTMOnly(nn.Module):
    """CNN-LSTM with LSTM component only (no CNN embedding)"""
    def __init__(self, f_len, lstm_hidden=128, lstm_layers=2, n_classes=10, bidirectional=False):
        super().__init__()
        # Remove CNN embedder, use raw projection
        self.proj = nn.Linear(f_len, lstm_hidden)
        self.lstm = nn.LSTM(lstm_hidden, lstm_hidden, lstm_layers, batch_first=True,
                           bidirectional=bidirectional, dropout=0.2)
        out_dim = lstm_hidden * (2 if bidirectional else 1)
        self.classifier = nn.Sequential(
            nn.Linear(out_dim, 128), nn.ReLU(), nn.Dropout(0.3),
            nn.Linear(128, n_classes)
        )

    def forward(self, x):
        # x: (B, T, F)
        x = self.proj(x)  # Simple projection instead of CNN
        out, _ = self.lstm(x)
        final = out[:, -1, :]
        return self.classifier(final)

class Transformer_NoPE(nn.Module):
    """Transformer without positional encoding"""
    def __init__(self, f_len, embed_dim=128, n_heads=4, n_layers=3, dim_feedforward=256, n_classes=10):
        super().__init__()
        self.embedder = CNNFrameEmbedder(f_len=f_len, embed_dim=embed_dim)
        # Remove positional encoding
        encoder_layer = nn.TransformerEncoderLayer(d_model=embed_dim, nhead=n_heads, dim_feedforward=dim_feedforward, batch_first=True)
        self.transformer = nn.TransformerEncoder(encoder_layer, num_layers=n_layers)
        self.classifier = nn.Sequential(nn.Linear(embed_dim, 128), nn.ReLU(), nn.Dropout(0.3), nn.Linear(128, n_classes))

    def forward(self, x):
        emb = self.embedder(x)  # (B, T, E)
        # Skip positional encoding
        out = self.transformer(emb)  # (B, T, E)
        pooled = out.mean(dim=1)     # (B, E)
        return self.classifier(pooled)

# -----------------------------
# FIXED: Utilities for models & experiments with proper ablation handling
# -----------------------------
def build_model(name, args, n_classes):
    name = name.lower()
    
    # Handle ablation variants
    if '_' in name and 'ablation' in name:
        base_name, ablation_type = name.split('_ablation_')
    else:
        base_name, ablation_type = name, 'full'
    
    if base_name == 'mlp':
        return MLPClassifier(f_len=args.f_len, seq_len=args.seq_len, hidden=args.mlp_hidden, n_classes=n_classes)
    elif base_name == 'cnn':
        return CNNOnlyClassifier(f_len=args.f_len, seq_len=args.seq_len, embed_dim=args.embed_dim, n_classes=n_classes)
    elif base_name == 'lstm':
        return LSTMOnlyClassifier(f_len=args.f_len, seq_len=args.seq_len, hidden=args.lstm_hidden, n_layers=args.lstm_layers, n_classes=n_classes, bidirectional=args.bidirectional)
    elif base_name == 'cnn_lstm' or base_name == 'baseline':
        if ablation_type == 'cnn_only':
            return CNN_LSTM_CNNOnly(f_len=args.f_len, embed_dim=args.embed_dim, n_classes=n_classes)
        elif ablation_type == 'lstm_only':
            return CNN_LSTM_LSTMOnly(f_len=args.f_len, lstm_hidden=args.lstm_hidden, lstm_layers=args.lstm_layers, n_classes=n_classes, bidirectional=args.bidirectional)
        else:  # full
            return CNN_LSTM_Classifier(f_len=args.f_len, embed_dim=args.embed_dim, lstm_hidden=args.lstm_hidden, lstm_layers=args.lstm_layers, n_classes=n_classes, bidirectional=args.bidirectional)
    elif base_name == 'gru':
        return GRUClassifier(f_len=args.f_len, embed_dim=args.embed_dim, rnn_hidden=args.lstm_hidden, rnn_layers=args.lstm_layers, n_classes=n_classes, bidirectional=args.bidirectional)
    elif base_name == 'transformer':
        if ablation_type == 'no_pe':
            return Transformer_NoPE(f_len=args.f_len, embed_dim=args.embed_dim, n_heads=args.n_heads, n_layers=args.tfm_layers, dim_feedforward=args.tfm_ff, n_classes=n_classes)
        else:  # full
            return TransformerClassifier(f_len=args.f_len, embed_dim=args.embed_dim, n_heads=args.n_heads, n_layers=args.tfm_layers, dim_feedforward=args.tfm_ff, n_classes=n_classes)
    elif base_name == 'tcn':
        return TCNClassifier(f_len=args.f_len, seq_len=args.seq_len, n_channels=args.tcn_channels, kernel_size=args.tcn_kernel, n_classes=n_classes)
    else:
        raise ValueError(f"Unknown model name: {name}")

def apply_ablation(model_name, ablation):
    """
    Returns proper model name for ablation studies
    """
    if ablation == 'full':
        return model_name
    elif ablation == 'cnn_only':
        return f"{model_name}_ablation_cnn_only"
    elif ablation == 'lstm_only':
        return f"{model_name}_ablation_lstm_only"
    elif ablation == 'no_pe':
        return f"{model_name}_ablation_no_pe"
    elif ablation == 'no_seq':
        return f"{model_name}_ablation_cnn_only"  # Same as cnn_only for sequence models
    else:
        return model_name

# -----------------------------
# Train / Eval loops (with comprehensive safety checks)
# -----------------------------
def safe_model_forward(model, x, device):
    """Safe forward pass with comprehensive error handling"""
    try:
        # Ensure tensor is on correct device and properly formatted
        if x.device != device:
            x = x.to(device)
        
        # Ensure tensor is contiguous
        if not x.is_contiguous():
            x = x.contiguous()
            
        return model(x)
    except Exception as e:
        print(f"ERROR in model forward pass: {e}")
        print(f"Input shape: {x.shape}, device: {x.device}")
        print(f"Model device: {next(model.parameters()).device}")
        raise

def train_epoch(model, loader, optim, criterion, device, epoch):
    print(f"[INFO] Training epoch {epoch} ...")
    model.train()
    losses, preds, trues = [], [], []
    
    # CRITICAL: Test a single batch first to catch issues early
    test_batch = None
    for i, (x_test, y_test) in enumerate(loader):
        test_batch = (x_test, y_test)
        break
    
    if test_batch:
        try:
            x_test, y_test = test_batch
            x_test, y_test = x_test.to(device), y_test.to(device)
            with torch.no_grad():
                _ = safe_model_forward(model, x_test, device)
            print("[SAFETY CHECK] Single batch forward pass successful")
        except Exception as e:
            print(f"[SAFETY CHECK FAILED] Error in test forward pass: {e}")
            return 0.0, 0.0
    
    for batch_idx, (x, y) in enumerate(tqdm(loader, desc=f"Epoch {epoch} Training", ncols=100)):
        try:
            # CRITICAL: Explicit device transfer with error checking
            x = x.to(device, non_blocking=False)
            y = y.to(device, non_blocking=False)
            
            # Ensure tensors are properly formatted
            if not x.is_contiguous():
                x = x.contiguous()
            
            optim.zero_grad()
            
            # Safe forward pass
            logits = safe_model_forward(model, x, device)
            loss = criterion(logits, y)
            
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 5.0)
            optim.step()
            
            losses.append(loss.item())
            preds.extend(torch.argmax(logits, dim=1).cpu().numpy().tolist())
            trues.extend(y.cpu().numpy().tolist())
            
            if batch_idx % 10 == 0:
                print(f"   [DEBUG] Epoch {epoch} | Batch {batch_idx}/{len(loader)} | Loss={loss.item():.4f}")
                
        except Exception as e:
            print(f"ERROR in batch {batch_idx}: {e}")
            # Continue with next batch instead of crashing completely
            continue

    acc = accuracy_score(trues, preds) if len(trues) > 0 else 0.0
    avg_loss = np.mean(losses) if len(losses) > 0 else 0.0
    print(f"[INFO] Epoch {epoch} completed | Avg Loss={avg_loss:.4f}, Acc={acc:.4f}")
    return avg_loss, acc

def eval_epoch(model, loader, criterion, device, stage="Validation"):
    print(f"[INFO] Running {stage} ...")
    model.eval()
    losses, preds, trues = [], [], []
    with torch.no_grad():
        for batch_idx, (x, y) in enumerate(tqdm(loader, desc=f"{stage}", ncols=100)):
            try:
                x, y = x.to(device), y.to(device)
                if not x.is_contiguous():
                    x = x.contiguous()
                logits = safe_model_forward(model, x, device)
                loss = criterion(logits, y)
                losses.append(loss.item())
                preds.extend(torch.argmax(logits, dim=1).cpu().numpy().tolist())
                trues.extend(y.cpu().numpy().tolist())
            except Exception as e:
                print(f"ERROR in {stage} batch {batch_idx}: {e}")
                continue

    acc = accuracy_score(trues, preds) if len(trues) > 0 else 0.0
    f1_macro = f1_score(trues, preds, average='macro') if len(trues) > 0 else 0.0
    avg_loss = np.mean(losses) if len(losses) > 0 else 0.0
    print(f"[INFO] {stage} completed | Loss={avg_loss:.4f}, Acc={acc:.4f}, F1={f1_macro:.4f}")
    return avg_loss, acc, f1_macro, trues, preds

# -----------------------------
# Plot helpers (save files)
# -----------------------------
def plot_curves(history, out_prefix):
    ensure_dir(os.path.dirname(out_prefix) or ".")
    plt.figure()
    plt.plot(history['train_loss'], label="Train Loss")
    plt.plot(history['val_loss'], label="Val Loss")
    plt.legend(); plt.title("Loss Curve"); plt.savefig(f"{out_prefix}_loss_curve.png"); plt.close()

    plt.figure()
    plt.plot(history['train_acc'], label="Train Acc")
    plt.plot(history['val_acc'], label="Val Acc")
    plt.legend(); plt.title("Accuracy Curve"); plt.savefig(f"{out_prefix}_acc_curve.png"); plt.close()

def plot_confusion_matrix(trues, preds, classes, out_path):
    cm = confusion_matrix(trues, preds, labels=list(range(len(classes))))
    plt.figure(figsize=(10,8))
    sns.heatmap(cm, annot=True, fmt="d", cmap="Blues", xticklabels=classes, yticklabels=classes)
    plt.title("Confusion Matrix"); plt.ylabel("True"); plt.xlabel("Predicted")
    plt.savefig(out_path); plt.close()

# -----------------------------
# FIXED: Experiment runner with proper ablation studies
# -----------------------------
def main(args):
    set_seed(args.seed)
    
    # CRITICAL: Force CPU and disable all GPU/MPS
    torch.backends.mps.enabled = False
    torch.backends.cudnn.enabled = False
    device = torch.device("cpu")
    
    # Set thread limits for stability
    torch.set_num_threads(1)

    stage("Environment Setup")
    debug("Using CPU device (MPS and CUDA disabled for stability)")

    stage("Loading CSV files")
    csvs = sorted(glob(os.path.join(args.data_dir, "*.csv")))
    if not csvs:
        raise RuntimeError("No CSVs found in dataset path")
    debug(f"Found {len(csvs)} CSV files")

    # Build file->label mapping
    label_map = {}
    file_label_list = []
    for p in csvs:
        cls = os.path.basename(p).split('_')[0]
        if cls not in label_map:
            label_map[cls] = len(label_map)
        file_label_list.append((p, label_map[cls]))
    debug(f"Classes detected: {label_map}")

    stage("Building dataset (this can take a while)")
    freqs = sorted(pd.read_csv(csvs[0])['f[GHz]'].unique().tolist())
    args.f_len = len(freqs)
    dataset = RCSDataset(file_label_list, freqs=freqs, seq_len=args.seq_len, step=args.step, normalize=args.normalize)

    # Subset selection (class-balanced if requested)
    indices = None
    if args.subset is not None and args.subset < len(dataset):
        stage("Selecting class-balanced subset")
        debug(f"Selecting a class-balanced subset of {args.subset} samples")
        class_indices = defaultdict(list)
        for idx, (_, label) in enumerate(dataset.samples):
            class_indices[label].append(idx)
        n_classes = len(class_indices)
        n_per_class = max(1, args.subset // n_classes)
        subset_indices = []
        counts_selected = {}
        for label, idxs in class_indices.items():
            if len(idxs) <= n_per_class:
                selected = idxs.copy()
            else:
                selected = random.sample(idxs, n_per_class)
            subset_indices.extend(selected)
            counts_selected[label] = len(selected)
            debug(f"Class {label} ({[k for k,v in label_map.items() if v==label][0]}): {len(selected)} samples selected")
        indices = subset_indices
    else:
        indices = list(range(len(dataset)))

    # Print global class distribution on selected indices
    y_all = [dataset.samples[i][1] for i in indices]
    counts = Counter(y_all)
    debug("Selected sample counts per class (label -> count):")
    for lbl, cnt in sorted(counts.items()):
        cls_name = [k for k,v in label_map.items() if v==lbl][0]
        debug(f"  {lbl} ({cls_name}): {cnt}")

    # Split (stratified)
    train_idx, test_idx = train_test_split(indices, test_size=args.test_size, stratify=y_all, random_state=args.seed)
    y_train = [dataset.samples[i][1] for i in train_idx]
    train_idx, val_idx = train_test_split(train_idx, test_size=args.val_size/(1-args.test_size), stratify=y_train, random_state=args.seed)

    # Log splits
    debug(f"Dataset split: train={len(train_idx)}, val={len(val_idx)}, test={len(test_idx)}")
    debug("Train class counts:")
    for lbl, cnt in sorted(Counter([dataset.samples[i][1] for i in train_idx]).items()):
        debug(f"  {lbl} ({[k for k,v in label_map.items() if v==lbl][0]}): {cnt}")

    # DataLoaders - CRITICAL: Single-threaded with no multiprocessing
    train_loader = DataLoader(Subset(dataset, train_idx), batch_size=args.batch_size, shuffle=True, 
                             num_workers=0, pin_memory=False, multiprocessing_context=None)
    val_loader   = DataLoader(Subset(dataset, val_idx), batch_size=args.batch_size, 
                             num_workers=0, pin_memory=False, multiprocessing_context=None)
    test_loader  = DataLoader(Subset(dataset, test_idx), batch_size=args.batch_size, 
                             num_workers=0, pin_memory=False, multiprocessing_context=None)

    # Prepare experiment output folder
    timestamp = time.strftime("%Y%m%d_%H%M%S")
    results_root = os.path.join(args.output_dir, timestamp)
    ensure_dir(results_root)

    # FIXED: Prepare proper model/ablation combinations
    models_to_run = args.models
    ablations_to_run = args.ablations

    # Ensure baseline models are included
    baseline_models = ['CNN_LSTM', 'MLP', 'CNN', 'LSTM', 'GRU', 'Transformer']
    for baseline in baseline_models:
        if baseline not in models_to_run:
            models_to_run.append(baseline)

    summary_table = []

    # FIXED: Loop over ALL model/ablation combinations
    debug(f"Models to run: {models_to_run}")
    debug(f"Ablations to run: {ablations_to_run}")

    for model_name in models_to_run:
        for ablation in ablations_to_run:
            # Apply proper ablation naming
            actual_model_name = apply_ablation(model_name, ablation)
            combo_name = f"{model_name}_{ablation}" if ablation != 'full' else model_name
            
            stage(f"Experiment: {combo_name}")
            exp_dir = os.path.join(results_root, combo_name)
            ensure_dir(exp_dir)

            # Build model with proper ablation handling
            n_classes = len(label_map)
            try:
                model = build_model(actual_model_name, args, n_classes)
                model = model.to(device)
                debug(f"Model architecture: {actual_model_name}")
                debug(model)
            except Exception as e:
                debug(f"Failed to build model {actual_model_name}: {e}")
                continue

            # Optionally compute class weights for imbalanced data
            if args.use_class_weights:
                train_counts = Counter([dataset.samples[i][1] for i in train_idx])
                weights = [0.0] * n_classes
                for cls in range(n_classes):
                    weights[cls] = 1.0 / (train_counts.get(cls, 1))
                w_tensor = torch.tensor(weights, dtype=torch.float32).to(device)
                criterion = nn.CrossEntropyLoss(weight=w_tensor)
                debug(f"Using class weights: {weights}")
            else:
                criterion = nn.CrossEntropyLoss()

            optimizer = torch.optim.AdamW(model.parameters(), lr=args.lr, weight_decay=1e-4)
            scheduler = torch.optim.lr_scheduler.ReduceLROnPlateau(optimizer, mode='max', factor=0.5, patience=3, verbose=True) if args.use_scheduler else None

            history = {'train_loss': [], 'train_acc': [], 'val_loss': [], 'val_acc': []}
            best_val_f1 = -1.0
            best_ckpt = None

            for epoch in range(1, args.epochs + 1):
                print(f"\n===== Epoch {epoch}/{args.epochs} =====")
                tr_loss, tr_acc = train_epoch(model, train_loader, optimizer, criterion, device, epoch)
                val_loss, val_acc, val_f1, _, _ = eval_epoch(model, val_loader, criterion, device, stage="Validation")
                history['train_loss'].append(tr_loss); history['train_acc'].append(tr_acc)
                history['val_loss'].append(val_loss); history['val_acc'].append(val_acc)

                if scheduler is not None:
                    scheduler.step(val_f1)

                if val_f1 > best_val_f1:
                    best_val_f1 = val_f1
                    best_ckpt = {'model_state': model.state_dict(), 'label_map': label_map}
                    torch.save(best_ckpt, os.path.join(exp_dir, "best_model.pth"))
                    debug(f"New best model saved at val_f1={val_f1:.4f}")

            if best_ckpt is not None:
                model.load_state_dict(best_ckpt['model_state'])
            test_loss, test_acc, test_f1, trues, preds = eval_epoch(model, test_loader, criterion, device, stage="Test")
            debug(f"Test results - loss={test_loss:.4f}, acc={test_acc:.4f}, f1={test_f1:.4f}")

            present_labels = sorted(list(set(trues)))
            if len(present_labels) == len(label_map):
                target_names = [k for k,v in sorted(label_map.items(), key=lambda x:x[1])]
                clf_report = classification_report(trues, preds, target_names=target_names)
            else:
                present_names = []
                for lbl in present_labels:
                    name = [k for k,v in label_map.items() if v==lbl][0]
                    present_names.append(name)
                clf_report = classification_report(trues, preds, labels=present_labels, target_names=present_names)

            print("\n=== FINAL TEST RESULTS ===")
            print(f"Loss={test_loss:.4f}, Acc={test_acc:.4f}, F1={test_f1:.4f}")
            print(clf_report)

            result = {
                'combo': combo_name,
                'model': model_name,
                'ablation': ablation,
                'actual_model': actual_model_name,
                'test_loss': float(test_loss),
                'test_acc': float(test_acc),
                'test_f1': float(test_f1),
                'n_classes': len(label_map),
                'present_label_count': len(present_labels),
                'train_count': len(train_idx),
                'val_count': len(val_idx),
                'test_count': len(test_idx),
                'label_map': label_map,
            }
            with open(os.path.join(exp_dir, "results.json"), "w") as fh:
                json.dump(result, fh, indent=2)

            out_prefix = os.path.join(exp_dir, combo_name)
            try:
                plot_curves(history, out_prefix)
            except Exception as e:
                debug(f"Failed to plot curves: {e}")
            try:
                classes_order = [k for k,v in sorted(label_map.items(), key=lambda x:x[1])]
                plot_confusion_matrix(trues, preds, classes_order, os.path.join(exp_dir, "confusion_matrix.png"))
            except Exception as e:
                debug(f"Failed to plot confusion matrix: {e}")

            with open(os.path.join(exp_dir, "classification_report.txt"), "w") as fh:
                fh.write(clf_report)

            summary_table.append((combo_name, test_acc, test_f1, exp_dir))
            debug(f"Saved experiment outputs to: {exp_dir}")

    # FIXED: Generate ablation study comparison report
    stage("ABLATION STUDY SUMMARY")
    ablation_results = {}
    for name, acc, f1, path in summary_table:
        model_name = name.split('_')[0] if '_' in name else name
        ablation_type = 'full' if '_' not in name else '_'.join(name.split('_')[1:])
        
        if model_name not in ablation_results:
            ablation_results[model_name] = {}
        ablation_results[model_name][ablation_type] = {'acc': acc, 'f1': f1}
    
    print("\n=== ABLATION STUDY COMPARISON ===")
    for model_name, ablations in ablation_results.items():
        print(f"\n{model_name}:")
        for ablation_type, metrics in sorted(ablations.items()):
            print(f"  {ablation_type:15s} | Acc: {metrics['acc']:.4f} | F1: {metrics['f1']:.4f}")

    stage("Benchmark SUMMARY")
    print(f"{'Experiment':40s}  {'Acc':>6s}  {'MacroF1':>7s}  {'Path'}")
    for name, acc, f1, path in summary_table:
        print(f"{name:40s}  {acc:6.4f}  {f1:7.4f}  {path}")

    stage("All experiments finished")

if __name__ == "__main__":
    import argparse
    parser = argparse.ArgumentParser()
    parser.add_argument("--data_dir", type=str, required=True)
    parser.add_argument("--seq_len", type=int, default=32)
    parser.add_argument("--step", type=int, default=4)
    parser.add_argument("--batch-size", type=int, default=8)
    parser.add_argument("--epochs", type=int, default=30)
    parser.add_argument("--lr", type=float, default=1e-4)
    parser.add_argument("--embed-dim", type=int, default=128)
    parser.add_argument("--lstm-hidden", type=int, default=128)
    parser.add_argument("--lstm-layers", type=int, default=2)
    parser.add_argument("--bidirectional", action="store_true")
    parser.add_argument("--test-size", type=float, default=0.15)
    parser.add_argument("--val-size", type=float, default=0.15)
    parser.add_argument("--subset", type=int, default=None)
    parser.add_argument("--models", nargs="+", default=["CNN_LSTM", "MLP", "CNN", "LSTM", "GRU", "Transformer"])
    parser.add_argument("--ablations", nargs="+", default=["full", "cnn_only", "lstm_only", "no_pe"])
    parser.add_argument("--output-dir", type=str, default="results")
    parser.add_argument("--normalize", action="store_true", default=True)
    parser.add_argument("--use-class-weights", action="store_true")
    parser.add_argument("--use-scheduler", action="store_true")
    parser.add_argument("--mlp-hidden", type=int, default=512)
    parser.add_argument("--n-heads", dest="n_heads", type=int, default=4)
    parser.add_argument("--tfm-layers", dest="tfm_layers", type=int, default=3)
    parser.add_argument("--tfm-ff", dest="tfm_ff", type=int, default=256)
    parser.add_argument("--tcn-channels", dest="tcn_channels", type=int, nargs="+", default=[64,128])
    parser.add_argument("--tcn-kernel", dest="tcn_kernel", type=int, default=3)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--prefer-mps", action="store_true")
    parser.add_argument("--force-cpu", action="store_true")
    args = parser.parse_args()

    set_seed(args.seed)
    main(args)