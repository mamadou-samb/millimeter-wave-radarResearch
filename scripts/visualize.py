# scripts/05_visualize.py
import os
import torch
from torchvision import datasets, transforms
from torch.utils.data import DataLoader
import matplotlib.pyplot as plt
from utils import setup_logger, save_plot
from scripts.03_train_cnn import SimpleCNN
import numpy as np

logger = setup_logger('logs/05_visualize.log')

SPECTRO_DIR = 'data/processed/spectrograms'
MODEL_PATH = 'outputs/models/cnn_model.pth'
OUTPUT_DIR = 'outputs/plots'
NUM_CLASSES = 2

transform = transforms.Compose([
    transforms.Resize((128,128)),
    transforms.ToTensor(),
    transforms.Lambda(lambda x: x.repeat(3,1,1))
])

dataset = datasets.ImageFolder(SPECTRO_DIR, transform=transform)
_, test_dataset = torch.utils.data.random_split(dataset, [int(0.8*len(dataset)), int(0.2*len(dataset))])
test_loader = DataLoader(test_dataset, batch_size=1, shuffle=True)

device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
model = SimpleCNN(num_classes=NUM_CLASSES).to(device)
model.load_state_dict(torch.load(MODEL_PATH))
model.eval()

# Visualize first 10 test samples
os.makedirs(OUTPUT_DIR, exist_ok=True)
count = 0
with torch.no_grad():
    for inputs, labels in test_loader:
        if count >= 10:
            break
        inputs, labels = inputs.to(device), labels.to(device)
        outputs = model(inputs)
        pred = torch.argmax(outputs, dim=1).item()
        label = labels.item()
        img = inputs[0].cpu().numpy().transpose(1,2,0)
        fig, ax = plt.subplots()
        ax.imshow(img[:,:,0], cmap='gray')
        ax.set_title(f'True: {dataset.classes[label]}, Pred: {dataset.classes[pred]}')
        save_plot(fig, f'{OUTPUT_DIR}/sample_{count}.png')
        count += 1
logger.info("Sample predictions visualized and saved.")
