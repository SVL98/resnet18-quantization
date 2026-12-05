import torch
from model import ResNet18
from dataset import get_dataloaders

DEVICE = "cuda" if torch.cuda.is_available() else "cpu"
NUM_CLASSES = 200

_, val_loader, classes = get_dataloaders(
    "./data/tiny-imagenet-200",
    batch_size=128,
    num_workers=4
)

model = ResNet18(num_classes=NUM_CLASSES).to(DEVICE)

checkpoint = torch.load(
    "checkpoints/best_resnet18.pth",
    map_location=DEVICE,
    weights_only=False
)

state_dict = checkpoint.get("model_state_dict", checkpoint)
model.load_state_dict(state_dict)
model.eval()

confusion = torch.zeros(
    NUM_CLASSES, NUM_CLASSES, dtype=torch.int64
)

with torch.no_grad():
    for images, labels in val_loader:
        images = images.to(DEVICE)
        labels = labels.to(DEVICE)

        predictions = model(images).argmax(dim=1)

        # Accumulate true-class vs predicted-class counts
        indices = labels * NUM_CLASSES + predictions
        counts = torch.bincount(
            indices, minlength=NUM_CLASSES * NUM_CLASSES
        )
        confusion += counts.reshape(NUM_CLASSES, NUM_CLASSES).cpu()

# Find classes with lowest accuracy
class_correct = confusion.diag()
class_total = confusion.sum(dim=1)
class_accuracy = 100.0 * class_correct / class_total.clamp(min=1)

worst_classes = torch.argsort(class_accuracy)[:10]

for class_idx in worst_classes:
    i = class_idx.item()

    print(f"\nTrue class: {classes[i]}")
    print(f"Accuracy: {class_accuracy[i].item():.2f}%")

    row = confusion[i].clone()
    row[i] = 0

    top_predictions = torch.argsort(row, descending=True)[:3]

    print("Most frequent incorrect predictions:")

    for pred_idx in top_predictions:
        j = pred_idx.item()
        count = row[j].item()
        percentage = 100.0 * count / class_total[i].item()

        print(
            f"  Predicted as {classes[j]}: "
            f"{count}/50 ({percentage:.1f}%)"
        )