# scripts/02_generate_spectrograms.py
import os
import numpy as np
import matplotlib.pyplot as plt
from scipy.signal import stft
from utils import setup_logger, save_plot

logger = setup_logger('logs/02_generate_spectrograms.log')

PROCESSED_DIR = 'data/processed'
SPECTRO_DIR = 'data/processed/spectrograms'

def generate_spectrogram(file_path, save_dir, nperseg=128, noverlap=64):
    try:
        data = np.load(file_path)
        f, t, Zxx = stft(data, nperseg=nperseg, noverlap=noverlap)
        fig, ax = plt.subplots()
        ax.pcolormesh(t, f, np.abs(Zxx), shading='gouraud')
        ax.set_ylabel('Frequency')
        ax.set_xlabel('Time')
        ax.set_title('Micro-Doppler Spectrogram')
        os.makedirs(save_dir, exist_ok=True)
        save_path = os.path.join(save_dir, os.path.basename(file_path).replace('.npy', '.png'))
        save_plot(fig, save_path)
        logger.info(f"Spectrogram saved: {save_path}")
    except Exception as e:
        logger.error(f"Error generating spectrogram for {file_path}: {e}")

def main():
    files = [f for f in os.listdir(PROCESSED_DIR) if f.endswith('.npy')]
    for f in files:
        generate_spectrogram(os.path.join(PROCESSED_DIR, f), SPECTRO_DIR)

if __name__ == "__main__":
    main()


