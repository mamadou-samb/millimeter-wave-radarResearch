#!/usr/bin/env python3
"""
visualize_rcs_dataset.py


# run like this : python visualize_rcs_dataset.py --csv "/Users/apple/Desktop/DroneDetectionMMware/data/datasets/Drone_RCS_Measurement_Dataset/F450.csv"

Visualize Drone RCS measurements for research:
"Simultaneous monitoring and identifying drone targets using millimeter-wave radar and a CNN"

Example usage:
    python visualize_rcs_dataset.py --csv "data/F450.csv"
"""

import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import argparse
import os

def visualize_rcs(csv_path: str, out_dir: str = "plots"):
    # Load the CSV file
    df = pd.read_csv(csv_path)
    if not set(["f[GHz]", "theta[deg]", "phi[deg]", "RCS[dB]"]).issubset(df.columns):
        raise ValueError("CSV must contain columns: f[GHz], theta[deg], phi[deg], RCS[dB]")

    os.makedirs(out_dir, exist_ok=True)

    # Extract unique frequencies and sort
    freqs = np.sort(df["f[GHz]"].unique())
    thetas = np.sort(df["theta[deg]"].unique())

    print(f"[INFO] Loaded {len(df)} samples")
    print(f"[INFO] Frequencies: {freqs}")
    print(f"[INFO] Theta range: {thetas[0]}° to {thetas[-1]}°")

    # --------------------------------------------------------
    # 1️⃣ Plot RCS vs theta for selected frequencies
    # --------------------------------------------------------
    plt.figure(figsize=(10, 6))
    selected_freqs = freqs[:min(5, len(freqs))]  # up to 5 frequencies
    for f in selected_freqs:
        subset = df[df["f[GHz]"] == f]
        plt.plot(subset["theta[deg]"], subset["RCS[dB]"], label=f"{f} GHz", lw=2)

    plt.title("RCS vs. Angle for Selected Frequencies")
    plt.xlabel("Theta [deg]")
    plt.ylabel("RCS [dB]")
    plt.legend()
    plt.grid(True)
    plt.tight_layout()
    plt.savefig(os.path.join(out_dir, "rcs_vs_angle.png"), dpi=300)
    plt.show()

    # --------------------------------------------------------
    # 2️⃣ Build 2D RCS "image" (Frequency vs Theta)
    # --------------------------------------------------------
    pivot_df = df.pivot_table(
        index="f[GHz]", columns="theta[deg]", values="RCS[dB]"
    ).sort_index(ascending=True)

    plt.figure(figsize=(10, 6))
    im = plt.imshow(
        pivot_df.values,
        extent=[thetas.min(), thetas.max(), freqs.min(), freqs.max()],
        aspect="auto",
        origin="lower",
        cmap="viridis"
    )
    plt.title("2D RCS Heatmap (Frequency vs. Theta)")
    plt.xlabel("Theta [deg]")
    plt.ylabel("Frequency [GHz]")
    plt.colorbar(im, label="RCS [dB]")
    plt.tight_layout()
    plt.savefig(os.path.join(out_dir, "rcs_heatmap.png"), dpi=300)
    plt.show()

    print(f"[INFO] Saved visualizations to '{out_dir}/'")

# ------------------------------------------------------------
# Entry point
# ------------------------------------------------------------
if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Visualize Drone RCS dataset.")
    parser.add_argument("--csv", type=str, required=True, help="Path to RCS CSV file")
    parser.add_argument("--out", type=str, default="plots", help="Output folder for plots")
    args = parser.parse_args()

    visualize_rcs(args.csv, args.out)
