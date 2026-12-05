import torch
import torch.nn as nn
import pandas as pd
from torch.utils.data import DataLoader
from model import ResNet18
from dataset import get_dataloaders

DEVICE = "cuda" if torch.cuda.is_available() else "cpu"

# Load validation data
_, val_loader, classes = get_dataloaders(
    root="./data/tiny-imagenet-200",
    batch_size=128,
    num_workers=4
)

# Load best checkpoint
model = ResNet18(num_classes=200).to(DEVICE)
checkpoint = torch.load(
    "checkpoints/best_resnet18.pth",
    map_location=DEVICE,
    weights_only=False
)

# Accommodate either a raw state_dict or checkpoint dictionary
state_dict = checkpoint.get("model_state_dict", checkpoint) \
    if isinstance(checkpoint, dict) else checkpoint

model.load_state_dict(state_dict)
model.eval()

correct = [0] * 200
total = [0] * 200

with torch.no_grad():
    for images, labels in val_loader:
        images = images.to(DEVICE)
        labels = labels.to(DEVICE)

        outputs = model(images)
        predictions = outputs.argmax(dim=1)

        for label, prediction in zip(labels, predictions):
            label = label.item()
            total[label] += 1
            if prediction.item() == label:
                correct[label] += 1

results = []

for i, class_name in enumerate(classes):
    accuracy = 100 * correct[i] / total[i] if total[i] else 0
    results.append({
        "class_id": class_name,
        "correct": correct[i],
        "total": total[i],
        "accuracy": accuracy
    })

df = pd.DataFrame(results)
df = df.sort_values("accuracy")

df.to_csv("logs/classwise_accuracy.csv", index=False)

print("\nLowest 15 performing classes:")
print(df.head(15).to_string(index=False))

print("\nHighest 15 performing classes:")
print(df.tail(15).sort_values("accuracy", ascending=False).to_string(index=False))

print("\nOverall accuracy:", 100 * sum(correct) / sum(total))

import torch
from model import ResNet18
from dataset import get_dataloaders

DEVICE = "cuda" if torch.cuda.is_available() else "cpu"

_, val_loader, _ = get_dataloaders(
    "./data/tiny-imagenet-200",
    batch_size=128,
    num_workers=4
)

model = ResNet18(num_classes=200).to(DEVICE)

checkpoint = torch.load(
    "checkpoints/best_resnet18.pth",
    map_location=DEVICE,
    weights_only=False
)

state_dict = checkpoint.get("model_state_dict", checkpoint)
model.load_state_dict(state_dict)
model.eval()

top1_correct = 0
top5_correct = 0
total = 0

with torch.no_grad():
    for images, labels in val_loader:
        images = images.to(DEVICE)
        labels = labels.to(DEVICE)

        outputs = model(images)

        top5_predictions = outputs.topk(5, dim=1).indices

        top1_correct += (
            top5_predictions[:, 0] == labels
        ).sum().item()

        top5_correct += (
            top5_predictions == labels.unsqueeze(1)
        ).any(dim=1).sum().item()

        total += labels.size(0)

print(f"Top-1 Accuracy: {100 * top1_correct / total:.2f}%")
print(f"Top-5 Accuracy: {100 * top5_correct / total:.2f}%")