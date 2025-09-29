# scripts/01_preprocess.py
import os
import numpy as np
from utils import setup_logger

logger = setup_logger('logs/01_preprocess.log')

RAW_DATA_DIR = 'data/raw'
PROCESSED_DATA_DIR = 'data/processed'

def preprocess_file(file_path, save_dir):
    try:
        data = np.load(file_path)  # Assuming dataset provides .npy files for IQ data
        # Normalize
        magnitude = np.abs(data)
        magnitude = (magnitude - magnitude.min()) / (magnitude.max() - magnitude.min())
        # Save processed
        os.makedirs(save_dir, exist_ok=True)
        save_path = os.path.join(save_dir, os.path.basename(file_path))
        np.save(save_path, magnitude)
        logger.info(f"Processed and saved {file_path} to {save_path}")
    except Exception as e:
        logger.error(f"Error processing {file_path}: {e}")

def main():
    files = [f for f in os.listdir(RAW_DATA_DIR) if f.endswith('.npy')]
    for f in files:
        preprocess_file(os.path.join(RAW_DATA_DIR, f), PROCESSED_DATA_DIR)

if __name__ == "__main__":
    main()
