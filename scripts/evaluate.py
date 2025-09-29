# scripts/04_evaluate.py
import os
import torch
from torchvision import datasets, transforms
from torch.utils.data import DataLoader
from sklearn.metrics import confusion_matrix, classification_report
import numpy as np
from utils import setup_logger, plot_confusion_matrix, set_seed

logger = setup_logger('logs/04_evaluate.log')
set_seed(42)

SPECTRO_DIR = 'data/processed/spectrograms'
MODEL_PATH = 'outputs/models/cnn_model.pth'
NUM_CLASSES = 2
OUTPUT_DIR = 'outputs'

transform = transforms.Compose([
    transforms.Resize((128,128)),
    transforms.ToTensor(),
    transforms.Lambda(lambda x: x.repeat(3,1,1))
])

dataset = datasets.ImageFolder(SPECTRO_DIR, transform=transform)
train_size = int(0.8*len(dataset))
val_size = len(dataset) - train_size
_, test_dataset = torch.utils.data.random_split(dataset, [train_size, val_size])
test_loader = DataLoader(test_dataset, batch_size=16, shuffle=False)

device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

from scripts.03_train_cnn import SimpleCNN
model = SimpleCNN(num_classes=NUM_CLASSES).to(device)
model.load_state_dict(torch.load(MODEL_PATH))
model.eval()

all_preds, all_labels = [], []
with torch.no_grad():
    for inputs, labels in test_loader:
        inputs, labels = inputs.to(device), labels.to(device)
        outputs = model(inputs)
        preds = torch.argmax(outputs, dim=1)
        all_preds.extend(preds.cpu().numpy())
        all_labels.extend(labels.cpu().numpy())

# Confusion Matrix
cm = confusion_matrix(all_labels, all_preds)
os.makedirs(f'{OUTPUT_DIR}/plots', exist_ok=True)
plot_confusion_matrix(cm, dataset.classes, f'{OUTPUT_DIR}/plots/confusion_matrix.png')

# Classification report
report = classification_report(all_labels, all_preds, target_names=dataset.classes, output_dict=True)
np.savetxt(f'{OUTPUT_DIR}/classification_report.csv', np.array([[k, v] for k,v in report.items()]), fmt='%s')
logger.info("Evaluation completed. Confusion matrix and classification report saved.")
