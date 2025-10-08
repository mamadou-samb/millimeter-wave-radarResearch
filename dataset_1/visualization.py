#!/usr/bin/env python3
"""
plot_rcs_signatures.py

Visualize Radar Cross Section (RCS) patterns for drone classes
from the Drone_RCS_Measurement_Dataset.

Usage:
    python plot_rcs_signatures.py --data_dir "/path/to/Drone_RCS_Measurement_Dataset" --show
"""

import os
import glob
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
import argparse

def load_data(data_dir):
    """Load all CSV files and concatenate them into one DataFrame."""
    data_dir = os.path.abspath(data_dir)
    print(f"📂 Looking for CSVs in: {data_dir}")

    csv_files = sorted(glob.glob(os.path.join(data_dir, "*.csv")))
    if not csv_files:
        print("❌ No CSV files found!")
        return None

    print(f"✅ Found {len(csv_files)} CSV files:")
    for f in csv_files:
        print(f"   - {os.path.basename(f)}")

    dfs = []
    for f in csv_files:
        try:
            df = pd.read_csv(f)
            # Infer label from filename (e.g., "M100_HH.csv" -> "M100")
            label = os.path.basename(f).split("_")[0]
            df["label"] = label
            dfs.append(df)
        except Exception as e:
            print(f"⚠️ Failed to read {f}: {e}")

    df_all = pd.concat(dfs, ignore_index=True)
    print(f"✅ Loaded {len(df_all)} total rows.")
    print(f"🏷️ Labels found: {df_all['label'].unique().tolist()}")
    print(f"📊 Columns: {list(df_all.columns)}")

    return df_all


def plot_rcs_vs_frequency(df, output_dir, show=False):
    """Plot RCS vs frequency for each class."""
    os.makedirs(output_dir, exist_ok=True)

    freq_col = [c for c in df.columns if "f" in c or "Freq" in c][0]
    rcs_col = [c for c in df.columns if "RCS" in c or "rcs" in c][0]

    for label in df["label"].unique():
        subset = df[df["label"] == label]
        if subset.empty:
            continue

        plt.figure(figsize=(8,5))
        plt.plot(subset[freq_col], subset[rcs_col], ".", alpha=0.3, label=label)
        plt.title(f"RCS vs Frequency — {label}")
        plt.xlabel(freq_col)
        plt.ylabel(rcs_col)
        plt.legend()
        plt.tight_layout()

        save_path = os.path.join(output_dir, f"RCS_{label}.png")
        plt.savefig(save_path, dpi=300)
        if show:
            plt.show()
        plt.close()
        print(f"💾 Saved: {save_path}")


def main(args):
    print("🚀 Starting RCS visualization...")
    if not os.path.exists(args.data_dir):
        print("❌ Dataset path not found!")
        return

    df = load_data(args.data_dir)
    if df is None:
        print("⚠️ No data loaded, exiting.")
        return

    output_dir = os.path.join(args.data_dir, "visuals")
    plot_rcs_vs_frequency(df, output_dir, show=args.show)
    print("✅ Done. Check your 'visuals' folder for generated plots.")


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--data_dir", required=True, help="Path to dataset folder")
    parser.add_argument("--show", action="store_true", help="Display plots interactively")
    args = parser.parse_args()
    main(args)
