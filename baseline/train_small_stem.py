
import os
import csv
import time
import random
import numpy as np
import torch
import torch.nn as nn
import matplotlib.pyplot as plt

from torch.optim import SGD
from torch.optim.lr_scheduler import MultiStepLR

from model_small_stem import ResNet18SmallStem
from dataset import get_dataloaders


# ============================================================
# 1. CONFIGURATION
# ============================================================

CONFIG = {
    "dataset_path": "./data/tiny-imagenet-200",

    "batch_size": 128,
    "epochs": 150,

    "learning_rate": 0.1,
    "momentum": 0.9,
    "weight_decay": 0.0001,

    "num_workers": 4,

    # Scaled proportionally from the original 100-epoch schedule
    "milestones": [90, 120],
    "gamma": 0.1,

    "num_classes": 200,
    "seed": 42
}

CHECKPOINT_DIR = "checkpoints/small_stem_resnet18"
LOG_DIR = "logs/small_stem_resnet18"

os.makedirs(CHECKPOINT_DIR, exist_ok=True)
os.makedirs(LOG_DIR, exist_ok=True)


# ============================================================
# 2. REPRODUCIBILITY
# ============================================================

def set_seed(seed):
    random.seed(seed)
    np.random.seed(seed)

    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)


# ============================================================
# 3. TRAINING FUNCTION
# ============================================================

def train_one_epoch(model, loader, criterion, optimizer, device):

    model.train()

    running_loss = 0.0
    correct = 0
    total = 0

    for images, labels in loader:

        images = images.to(device, non_blocking=True)
        labels = labels.to(device, non_blocking=True)

        optimizer.zero_grad(set_to_none=True)

        outputs = model(images)
        loss = criterion(outputs, labels)

        loss.backward()
        optimizer.step()

        batch_size = labels.size(0)

        running_loss += loss.item() * batch_size

        predictions = outputs.argmax(dim=1)

        correct += (predictions == labels).sum().item()
        total += batch_size

    epoch_loss = running_loss / total
    epoch_accuracy = 100.0 * correct / total

    return epoch_loss, epoch_accuracy


# ============================================================
# 4. VALIDATION FUNCTION
# ============================================================

@torch.no_grad()
def validate(model, loader, criterion, device):

    model.eval()

    running_loss = 0.0
    top1_correct = 0
    top5_correct = 0
    total = 0

    for images, labels in loader:

        images = images.to(device, non_blocking=True)
        labels = labels.to(device, non_blocking=True)

        outputs = model(images)

        loss = criterion(outputs, labels)

        batch_size = labels.size(0)

        running_loss += loss.item() * batch_size

        predictions = outputs.topk(5, dim=1).indices

        top1_correct += (
            predictions[:, 0] == labels
        ).sum().item()

        top5_correct += (
            predictions == labels.unsqueeze(1)
        ).any(dim=1).sum().item()

        total += batch_size

    val_loss = running_loss / total
    top1_accuracy = 100.0 * top1_correct / total
    top5_accuracy = 100.0 * top5_correct / total

    return val_loss, top1_accuracy, top5_accuracy


# ============================================================
# 5. SAVE CHECKPOINT
# ============================================================

def save_checkpoint(
    model,
    optimizer,
    scheduler,
    epoch,
    best_accuracy,
    path
):

    checkpoint = {
        "epoch": epoch,
        "model_state_dict": model.state_dict(),
        "optimizer_state_dict": optimizer.state_dict(),
        "scheduler_state_dict": scheduler.state_dict(),
        "best_accuracy": best_accuracy,
        "config": CONFIG
    }

    torch.save(checkpoint, path)


# ============================================================
# 6. SAVE TRAINING HISTORY
# ============================================================

def save_history(history):

    csv_path = os.path.join(
        LOG_DIR,
        "training_history.csv"
    )

    fieldnames = [
        "epoch",
        "learning_rate",
        "train_loss",
        "train_accuracy",
        "val_loss",
        "val_top1_accuracy",
        "val_top5_accuracy",
        "epoch_time_seconds"
    ]

    with open(csv_path, "w", newline="") as file:

        writer = csv.DictWriter(
            file,
            fieldnames=fieldnames
        )

        writer.writeheader()
        writer.writerows(history)


# ============================================================
# 7. GENERATE TRAINING PLOTS
# ============================================================

def plot_history(history):

    epochs = [x["epoch"] for x in history]

    train_loss = [x["train_loss"] for x in history]
    val_loss = [x["val_loss"] for x in history]

    train_accuracy = [x["train_accuracy"] for x in history]
    val_accuracy = [x["val_top1_accuracy"] for x in history]

    # Loss plot
    plt.figure(figsize=(9, 6))

    plt.plot(epochs, train_loss, label="Training Loss")
    plt.plot(epochs, val_loss, label="Validation Loss")

    plt.xlabel("Epoch")
    plt.ylabel("Loss")
    plt.title("Small-Stem ResNet-18: Loss")

    plt.legend()
    plt.grid(True, alpha=0.3)
    plt.tight_layout()

    plt.savefig(
        os.path.join(LOG_DIR, "loss_curve.png"),
        dpi=300
    )

    plt.close()

    # Accuracy plot
    plt.figure(figsize=(9, 6))

    plt.plot(
        epochs,
        train_accuracy,
        label="Training Accuracy"
    )

    plt.plot(
        epochs,
        val_accuracy,
        label="Validation Top-1 Accuracy"
    )

    plt.xlabel("Epoch")
    plt.ylabel("Accuracy (%)")
    plt.title("Small-Stem ResNet-18: Accuracy")

    plt.legend()
    plt.grid(True, alpha=0.3)
    plt.tight_layout()

    plt.savefig(
        os.path.join(LOG_DIR, "accuracy_curve.png"),
        dpi=300
    )

    plt.close()


# ============================================================
# 8. MAIN TRAINING PIPELINE
# ============================================================

def main():

    set_seed(CONFIG["seed"])

    device = torch.device(
        "cuda" if torch.cuda.is_available() else "cpu"
    )

    print("=" * 65)
    print("SMALL-STEM RESNET-18 TRAINING")
    print("=" * 65)

    print("Device:", device)

    if device.type == "cuda":
        print("GPU:", torch.cuda.get_device_name(0))
        print(
            "GPU Memory:",
            round(
                torch.cuda.get_device_properties(0).total_memory
                / (1024 ** 3),
                2
            ),
            "GB"
        )

    print("Epochs:", CONFIG["epochs"])
    print("Batch size:", CONFIG["batch_size"])
    print("Initial learning rate:", CONFIG["learning_rate"])
    print("Milestones:", CONFIG["milestones"])

    # --------------------------------------------------------
    # Load dataset
    # --------------------------------------------------------

    print("\nLoading dataset...")

    train_loader, val_loader, classes = get_dataloaders(
        root=CONFIG["dataset_path"],
        batch_size=CONFIG["batch_size"],
        num_workers=CONFIG["num_workers"]
    )

    print("Number of classes:", len(classes))
    print("Training images:", len(train_loader.dataset))
    print("Validation images:", len(val_loader.dataset))

    # --------------------------------------------------------
    # Create model
    # --------------------------------------------------------

    model = ResNet18SmallStem(
        num_classes=CONFIG["num_classes"]
    ).to(device)

    total_parameters = sum(
        parameter.numel()
        for parameter in model.parameters()
    )

    trainable_parameters = sum(
        parameter.numel()
        for parameter in model.parameters()
        if parameter.requires_grad
    )

    print("\nModel parameters:", f"{total_parameters:,}")
    print("Trainable parameters:", f"{trainable_parameters:,}")

    # --------------------------------------------------------
    # Loss, optimizer and scheduler
    # --------------------------------------------------------

    criterion = nn.CrossEntropyLoss()

    optimizer = SGD(
        model.parameters(),
        lr=CONFIG["learning_rate"],
        momentum=CONFIG["momentum"],
        weight_decay=CONFIG["weight_decay"]
    )

    scheduler = MultiStepLR(
        optimizer,
        milestones=CONFIG["milestones"],
        gamma=CONFIG["gamma"]
    )

    # --------------------------------------------------------
    # Training initialization
    # --------------------------------------------------------

    best_accuracy = 0.0
    history = []

    best_checkpoint_path = os.path.join(
        CHECKPOINT_DIR,
        "best_resnet18.pth"
    )

    latest_checkpoint_path = os.path.join(
        CHECKPOINT_DIR,
        "latest_resnet18.pth"
    )

    start_time = time.time()

    print("\nStarting training...\n")

    # --------------------------------------------------------
    # Epoch loop
    # --------------------------------------------------------

    for epoch in range(1, CONFIG["epochs"] + 1):

        epoch_start = time.time()

        current_lr = optimizer.param_groups[0]["lr"]

        train_loss, train_accuracy = train_one_epoch(
            model,
            train_loader,
            criterion,
            optimizer,
            device
        )

        val_loss, val_top1, val_top5 = validate(
            model,
            val_loader,
            criterion,
            device
        )

        epoch_time = time.time() - epoch_start

        # Update best checkpoint
        is_best = val_top1 > best_accuracy

        if is_best:
            best_accuracy = val_top1

            save_checkpoint(
                model,
                optimizer,
                scheduler,
                epoch,
                best_accuracy,
                best_checkpoint_path
            )

        # Save latest checkpoint every epoch
        save_checkpoint(
            model,
            optimizer,
            scheduler,
            epoch,
            best_accuracy,
            latest_checkpoint_path
        )

        # Record epoch metrics
        history.append({
            "epoch": epoch,
            "learning_rate": current_lr,
            "train_loss": train_loss,
            "train_accuracy": train_accuracy,
            "val_loss": val_loss,
            "val_top1_accuracy": val_top1,
            "val_top5_accuracy": val_top5,
            "epoch_time_seconds": epoch_time
        })

        # Save CSV after every epoch
        save_history(history)

        # Update learning rate after the epoch
        scheduler.step()

        # Display progress
        print("-" * 65)
        print(f"Epoch [{epoch}/{CONFIG['epochs']}]")

        print(f"Learning Rate     : {current_lr:.6f}")
        print(f"Train Loss        : {train_loss:.4f}")
        print(f"Train Accuracy    : {train_accuracy:.2f}%")

        print(f"Validation Loss   : {val_loss:.4f}")
        print(f"Validation Top-1  : {val_top1:.2f}%")
        print(f"Validation Top-5  : {val_top5:.2f}%")

        print(f"Best Top-1        : {best_accuracy:.2f}%")
        print(f"Epoch Time        : {epoch_time / 60:.2f} minutes")

        if is_best:
            print("New best checkpoint saved!")

    # --------------------------------------------------------
    # Final results
    # --------------------------------------------------------

    total_time = time.time() - start_time

    plot_history(history)

    print("\n" + "=" * 65)
    print("TRAINING COMPLETED")
    print("=" * 65)

    print(f"Best Validation Top-1: {best_accuracy:.2f}%")
    print(f"Total Training Time: {total_time / 3600:.2f} hours")

    print("\nSaved checkpoints:")
    print(best_checkpoint_path)
    print(latest_checkpoint_path)

    print("\nSaved logs:")
    print(os.path.join(LOG_DIR, "training_history.csv"))
    print(os.path.join(LOG_DIR, "loss_curve.png"))
    print(os.path.join(LOG_DIR, "accuracy_curve.png"))


if __name__ == "__main__":
    main()
