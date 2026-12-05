
import os
import csv
import json
import time
import random
import copy
import operator
from pathlib import Path

import numpy as np
from PIL import Image

import torch
import torch.nn as nn
import torch.optim as optim

from torch.utils.data import Dataset, DataLoader
from torchvision import transforms
from models.small_stem_resnet18 import ResNet18SmallStem

from torch.ao.quantization import (
    get_default_qat_qconfig,
    QConfigMapping,
    disable_observer,
    enable_observer
)

# Correct FX imports
from torch.ao.quantization.quantize_fx import (
    prepare_qat_fx,
    convert_fx
)


# ============================================================
# 1. EXPERIMENT CONFIGURATION
# ============================================================

PROJECT_DIR = Path(__file__).resolve().parent

DATA_ROOT = PROJECT_DIR / "data" / "tiny-imagenet-200"

FP32_CHECKPOINT = (
    PROJECT_DIR
    / "checkpoints"
    / "baseline"
    / "best_resnet18.pth"
)

CHECKPOINT_DIR = PROJECT_DIR / "checkpoints" / "qat" / "int8"
LOG_DIR = PROJECT_DIR / "logs" / "qat" / "int8"
EXPERIMENT_DIR = PROJECT_DIR / "experiments" / "qat" / "int8"
RESULT_DIR = PROJECT_DIR / "results" / "qat" / "int8"

for directory in [
    CHECKPOINT_DIR,
    LOG_DIR,
    EXPERIMENT_DIR,
    RESULT_DIR
]:
    directory.mkdir(parents=True, exist_ok=True)


CONFIG = {
    "experiment": "INT8 QAT",
    "architecture": "ResNet18SmallStem",
    "dataset": "Tiny ImageNet-200",
    "image_size": 64,
    "num_classes": 200,
    "epochs": 20,
    "batch_size": 128,
    "learning_rate": 0.001,
    "momentum": 0.9,
    "weight_decay": 0.0005,
    "num_workers": 4,
    "scheduler": "CosineAnnealingLR",
    "backend": "x86",
    "weight_quantization": "INT8 symmetric per-channel",
    "activation_quantization": "INT8 per-tensor affine",
    "observer_freeze_epoch": 15,
    "seed": 42
}

with open(EXPERIMENT_DIR / "qat_config.json", "w") as f:
    json.dump(CONFIG, f, indent=4)


# ============================================================
# 2. REPRODUCIBILITY AND DEVICE
# ============================================================

SEED = CONFIG["seed"]

random.seed(SEED)
np.random.seed(SEED)
torch.manual_seed(SEED)
torch.cuda.manual_seed_all(SEED)

torch.backends.cudnn.benchmark = True

if not torch.cuda.is_available():
    raise RuntimeError("CUDA is unavailable.")

DEVICE = torch.device("cuda")

print("=" * 65)
print("INT8 QUANTIZATION-AWARE TRAINING")
print("=" * 65)

print("PyTorch:", torch.__version__)
print("GPU:", torch.cuda.get_device_name(0))
print("CUDA:", torch.version.cuda)


# Model architecture imported from models/small_stem_resnet18.py

# ============================================================
# 4. TINY IMAGENET DATASET
# ============================================================

class TinyImageNetDataset(Dataset):

    def __init__(self, root, split="train", transform=None):

        self.root = Path(root)
        self.split = split
        self.transform = transform

        with open(self.root / "wnids.txt", "r") as f:

            self.classes = [
                line.strip()
                for line in f
                if line.strip()
            ]

        self.class_to_idx = {
            class_id: idx
            for idx, class_id in enumerate(self.classes)
        }

        self.samples = []

        if split == "train":

            train_dir = self.root / "train"

            for class_id in self.classes:

                image_dir = (
                    train_dir / class_id / "images"
                )

                for image_path in sorted(
                    image_dir.glob("*.JPEG")
                ):

                    self.samples.append(
                        (
                            image_path,
                            self.class_to_idx[class_id]
                        )
                    )

        elif split == "val":

            val_dir = self.root / "val"

            annotation_file = (
                val_dir / "val_annotations.txt"
            )

            image_dir = val_dir / "images"

            with open(annotation_file, "r") as f:

                for line in f:

                    parts = line.strip().split("\t")

                    image_name = parts[0]
                    class_id = parts[1]

                    if class_id not in self.class_to_idx:
                        raise ValueError(
                            f"Unknown class: {class_id}"
                        )

                    self.samples.append(
                        (
                            image_dir / image_name,
                            self.class_to_idx[class_id]
                        )
                    )

        else:

            raise ValueError(
                "Split must be train or val."
            )

        print(
            f"{split} dataset loaded: {len(self.samples)}"
        )

    def __len__(self):
        return len(self.samples)

    def __getitem__(self, index):

        image_path, label = self.samples[index]

        image = Image.open(image_path).convert("RGB")

        if self.transform is not None:
            image = self.transform(image)

        return image, label


# ============================================================
# 5. DATA PREPROCESSING
# ============================================================

train_transform = transforms.Compose([

    transforms.RandomCrop(64, padding=4),

    transforms.RandomHorizontalFlip(),

    transforms.ToTensor(),

    transforms.Normalize(
        mean=(0.4802, 0.4481, 0.3975),
        std=(0.2302, 0.2265, 0.2262)
    )
])

val_transform = transforms.Compose([

    transforms.ToTensor(),

    transforms.Normalize(
        mean=(0.4802, 0.4481, 0.3975),
        std=(0.2302, 0.2265, 0.2262)
    )
])


train_dataset = TinyImageNetDataset(
    DATA_ROOT,
    split="train",
    transform=train_transform
)

val_dataset = TinyImageNetDataset(
    DATA_ROOT,
    split="val",
    transform=val_transform
)


train_loader = DataLoader(
    train_dataset,
    batch_size=CONFIG["batch_size"],
    shuffle=True,
    num_workers=CONFIG["num_workers"],
    pin_memory=True,
    drop_last=False
)

val_loader = DataLoader(
    val_dataset,
    batch_size=CONFIG["batch_size"],
    shuffle=False,
    num_workers=CONFIG["num_workers"],
    pin_memory=True,
    drop_last=False
)

print("Training samples:", len(train_dataset))
print("Validation samples:", len(val_dataset))
print("Number of classes:", len(train_dataset.classes))


# ============================================================
# 6. LOAD FP32 CHECKPOINT
# ============================================================

if not FP32_CHECKPOINT.exists():

    raise FileNotFoundError(
        f"Checkpoint missing: {FP32_CHECKPOINT}"
    )

model = ResNet18SmallStem(num_classes=200)

checkpoint = torch.load(
    FP32_CHECKPOINT,
    map_location="cpu",
    weights_only=False
)

model.load_state_dict(
    checkpoint["model_state_dict"],
    strict=True
)

print("\nFP32 checkpoint loaded.")
print("Checkpoint epoch:", checkpoint["epoch"])
print("Original best accuracy:", checkpoint["best_accuracy"])

parameters = sum(
    p.numel()
    for p in model.parameters()
)

print("Model parameters:", parameters)


# ============================================================
# 7. LOSS AND EVALUATION
# ============================================================

criterion = nn.CrossEntropyLoss()


@torch.no_grad()
def evaluate(model, loader, device):

    model.eval()

    total_loss = 0.0
    correct_top1 = 0
    correct_top5 = 0
    total = 0

    for images, labels in loader:

        images = images.to(
            device,
            non_blocking=True
        )

        labels = labels.to(
            device,
            non_blocking=True
        )

        outputs = model(images)

        loss = criterion(outputs, labels)

        batch_size = labels.size(0)

        total_loss += loss.item() * batch_size

        predictions = outputs.topk(5, dim=1).indices

        correct = predictions.eq(
            labels.view(-1, 1)
        )

        correct_top1 += correct[:, :1].sum().item()
        correct_top5 += correct.sum().item()

        total += batch_size

    return (
        total_loss / total,
        100.0 * correct_top1 / total,
        100.0 * correct_top5 / total
    )


# ============================================================
# 8. FP32 BASELINE EVALUATION
# ============================================================

print("\n" + "=" * 65)
print("FP32 BASELINE EVALUATION")
print("=" * 65)

model = model.to(DEVICE)

fp32_loss, fp32_top1, fp32_top5 = evaluate(
    model,
    val_loader,
    DEVICE
)

print(f"FP32 loss: {fp32_loss:.4f}")
print(f"FP32 Top-1: {fp32_top1:.2f}%")
print(f"FP32 Top-5: {fp32_top5:.2f}%")


# ============================================================
# 9. PREPARE FX QAT MODEL
# ============================================================

print("\n" + "=" * 65)
print("PREPARING FX QAT MODEL")
print("=" * 65)

if "x86" not in torch.backends.quantized.supported_engines:

    raise RuntimeError(
        "x86 quantization backend is unavailable. "
        f"Available: {torch.backends.quantized.supported_engines}"
    )

torch.backends.quantized.engine = "x86"

# FX preparation is performed on CPU.
# The resulting fake-quantization model is moved to GPU.

model = model.cpu()
model.train()

qat_qconfig = get_default_qat_qconfig("x86")

qconfig_mapping = (
    QConfigMapping()
    .set_global(qat_qconfig)
)

example_inputs = (
    torch.randn(1, 3, 64, 64),
)

qat_model = prepare_qat_fx(
    model,
    qconfig_mapping,
    example_inputs
)

qat_model = qat_model.to(DEVICE)

print("FX QAT preparation successful.")
print("QAT device:", next(qat_model.parameters()).device)


# ============================================================
# 10. OPTIMIZER AND SCHEDULER
# ============================================================

optimizer = optim.SGD(
    qat_model.parameters(),
    lr=CONFIG["learning_rate"],
    momentum=CONFIG["momentum"],
    weight_decay=CONFIG["weight_decay"]
)

scheduler = optim.lr_scheduler.CosineAnnealingLR(
    optimizer,
    T_max=CONFIG["epochs"]
)


# ============================================================
# 11. TRAINING FUNCTION
# ============================================================

def train_one_epoch(model, loader, optimizer, device):

    model.train()

    running_loss = 0.0
    correct = 0
    total = 0

    for batch_index, (images, labels) in enumerate(loader):

        images = images.to(
            device,
            non_blocking=True
        )

        labels = labels.to(
            device,
            non_blocking=True
        )

        optimizer.zero_grad(set_to_none=True)

        outputs = model(images)

        loss = criterion(outputs, labels)

        loss.backward()

        optimizer.step()

        batch_size = labels.size(0)

        running_loss += loss.item() * batch_size

        predicted = outputs.argmax(dim=1)

        correct += predicted.eq(labels).sum().item()

        total += batch_size

        if (batch_index + 1) % 100 == 0:

            print(
                f"Batch [{batch_index + 1}/{len(loader)}] "
                f"Loss: {loss.item():.4f}"
            )

    return (
        running_loss / total,
        100.0 * correct / total
    )


# ============================================================
# 12. SAVE CHECKPOINT HELPER
# ============================================================

def get_cpu_state_dict(model):

    return {
        key: value.detach().cpu().clone()
        for key, value in model.state_dict().items()
    }


def save_training_history(history):

    if not history:
        return

    with open(
        LOG_DIR / "training_history.csv",
        "w",
        newline=""
    ) as f:

        writer = csv.DictWriter(
            f,
            fieldnames=history[0].keys()
        )

        writer.writeheader()
        writer.writerows(history)


# ============================================================
# 13. QAT TRAINING LOOP
# ============================================================

print("\n" + "=" * 65)
print("STARTING INT8 QAT TRAINING")
print("=" * 65)

best_accuracy = -1.0
best_epoch = -1
best_state = None

history = []

observers_frozen = False

start_time = time.time()

for epoch in range(1, CONFIG["epochs"] + 1):

    epoch_start = time.time()

    current_lr = optimizer.param_groups[0]["lr"]

    print("\n" + "-" * 65)

    print(
        f"Epoch [{epoch}/{CONFIG['epochs']}] "
        f"LR: {current_lr:.7f}"
    )

    # ---------------- Training ----------------

    train_loss, train_accuracy = train_one_epoch(
        qat_model,
        train_loader,
        optimizer,
        DEVICE
    )

    # ---------------- Observer freezing ----------------

    if (
        epoch == CONFIG["observer_freeze_epoch"]
        and not observers_frozen
    ):

        disable_observer(qat_model)

        observers_frozen = True

        print("Quantization observers frozen.")

    # ---------------- Validation ----------------

    qat_model.eval()

    # Freeze observer updates during validation.
    disable_observer(qat_model)

    val_loss, val_top1, val_top5 = evaluate(
        qat_model,
        val_loader,
        DEVICE
    )

    # Re-enable observers for the next training epoch
    # unless they have been permanently frozen.

    if not observers_frozen:

        enable_observer(qat_model)

    scheduler.step()

    epoch_time = time.time() - epoch_start

    print("\nResults")

    print(f"Train Loss: {train_loss:.4f}")
    print(f"Train Accuracy: {train_accuracy:.2f}%")
    print(f"Validation Loss: {val_loss:.4f}")
    print(f"Validation Top-1: {val_top1:.2f}%")
    print(f"Validation Top-5: {val_top5:.2f}%")
    print(f"Epoch Time: {epoch_time / 60:.2f} minutes")

    history.append({

        "epoch": epoch,
        "learning_rate": current_lr,
        "train_loss": train_loss,
        "train_accuracy": train_accuracy,
        "val_loss": val_loss,
        "val_top1": val_top1,
        "val_top5": val_top5,
        "epoch_time_seconds": epoch_time

    })

    save_training_history(history)

    # ---------------- Best checkpoint ----------------

    if val_top1 > best_accuracy:

        best_accuracy = val_top1
        best_epoch = epoch

        best_state = get_cpu_state_dict(qat_model)

        torch.save(
            {
                "epoch": epoch,
                "model_state_dict": best_state,
                "best_accuracy": best_accuracy,
                "config": CONFIG
            },
            CHECKPOINT_DIR / "best_int8_qat.pth"
        )

        print(
            f"Best checkpoint saved: {best_accuracy:.2f}%"
        )

    # ---------------- Latest checkpoint ----------------

    torch.save(
        {
            "epoch": epoch,
            "model_state_dict": get_cpu_state_dict(qat_model),
            "optimizer_state_dict": optimizer.state_dict(),
            "scheduler_state_dict": scheduler.state_dict(),
            "best_accuracy": best_accuracy,
            "config": CONFIG
        },
        CHECKPOINT_DIR / "latest_int8_qat.pth"
    )


total_training_time = time.time() - start_time


# ============================================================
# 14. RESTORE BEST QAT MODEL
# ============================================================

print("\n" + "=" * 65)
print("RESTORING BEST QAT CHECKPOINT")
print("=" * 65)

if best_state is None:

    raise RuntimeError("No valid QAT checkpoint was saved.")

qat_model.load_state_dict(best_state)

qat_model.eval()

disable_observer(qat_model)

print("Best epoch:", best_epoch)
print(f"Best QAT validation Top-1: {best_accuracy:.2f}%")


# ============================================================
# 15. CONVERT TO INT8
# ============================================================

print("\n" + "=" * 65)
print("CONVERTING QAT MODEL TO INT8")
print("=" * 65)

qat_model = qat_model.cpu()
qat_model.eval()

torch.backends.quantized.engine = "x86"

int8_model = convert_fx(qat_model)

int8_model.eval()

print("INT8 conversion successful.")


# ============================================================
# 16. VERIFY CONVERTED GRAPH
# ============================================================

graph_text = str(int8_model.graph)

print("\nConverted FX graph:")
print(graph_text)

quantized_operator_count = graph_text.count("quantized.")

print(
    "\nQuantized operator references:",
    quantized_operator_count
)

with open(
    RESULT_DIR / "converted_int8_graph.txt",
    "w"
) as f:

    f.write(graph_text)


# ============================================================
# 17. CPU VALIDATION
# ============================================================

print("\n" + "=" * 65)
print("INT8 CPU EVALUATION")
print("=" * 65)

cpu_val_loader = DataLoader(
    val_dataset,
    batch_size=CONFIG["batch_size"],
    shuffle=False,
    num_workers=CONFIG["num_workers"],
    pin_memory=False,
    drop_last=False
)

int8_loss, int8_top1, int8_top5 = evaluate(
    int8_model,
    cpu_val_loader,
    torch.device("cpu")
)

print(f"INT8 loss: {int8_loss:.4f}")
print(f"INT8 Top-1: {int8_top1:.2f}%")
print(f"INT8 Top-5: {int8_top5:.2f}%")


# ============================================================
# 18. SAVE CONVERTED MODEL
# ============================================================

state_path = (
    CHECKPOINT_DIR / "int8_qat_state_dict.pth"
)

torch.save(
    int8_model.state_dict(),
    state_path
)

model_path = (
    CHECKPOINT_DIR / "int8_qat_model.pth"
)

torch.save(
    int8_model,
    model_path
)

print("Converted INT8 state_dict saved.")
print("Converted INT8 model saved.")


# ============================================================
# 19. MODEL FILE SIZES
# ============================================================

def file_size_mb(path):

    if path.exists():

        return path.stat().st_size / (1024 ** 2)

    return None


qat_checkpoint_size = file_size_mb(
    CHECKPOINT_DIR / "best_int8_qat.pth"
)

int8_state_size = file_size_mb(state_path)

int8_model_size = file_size_mb(model_path)


# ============================================================
# 20. FINAL COMPARISON
# ============================================================

top1_drop = fp32_top1 - int8_top1
top5_drop = fp32_top5 - int8_top5

print("\n" + "=" * 65)
print("FINAL INT8 QAT RESULTS")
print("=" * 65)

print(
    f"{'Metric':<25}"
    f"{'FP32':>15}"
    f"{'INT8 QAT':>15}"
)

print("-" * 55)

print(
    f"{'Top-1 Accuracy':<25}"
    f"{fp32_top1:>14.2f}%"
    f"{int8_top1:>14.2f}%"
)

print(
    f"{'Top-5 Accuracy':<25}"
    f"{fp32_top5:>14.2f}%"
    f"{int8_top5:>14.2f}%"
)

print(
    f"{'Validation Loss':<25}"
    f"{fp32_loss:>15.4f}"
    f"{int8_loss:>15.4f}"
)

print("\nAccuracy degradation:")

print(f"Top-1: {top1_drop:.2f} percentage points")
print(f"Top-5: {top5_drop:.2f} percentage points")

print("\nModel sizes:")

print(f"QAT checkpoint: {qat_checkpoint_size:.2f} MB")
print(f"INT8 state_dict: {int8_state_size:.2f} MB")
print(f"INT8 full model: {int8_model_size:.2f} MB")

print(
    f"\nTotal QAT training time: "
    f"{total_training_time / 3600:.2f} hours"
)


# ============================================================
# 21. SAVE FINAL RESULTS
# ============================================================

final_results = {

    "experiment": "INT8 QAT",
    "architecture": "ResNet18SmallStem",

    "fp32_top1": fp32_top1,
    "fp32_top5": fp32_top5,
    "fp32_loss": fp32_loss,

    "qat_best_epoch": best_epoch,
    "qat_best_top1": best_accuracy,

    "int8_qat_top1": int8_top1,
    "int8_qat_top5": int8_top5,
    "int8_qat_loss": int8_loss,

    "top1_degradation_pp": top1_drop,
    "top5_degradation_pp": top5_drop,

    "qat_checkpoint_size_mb": qat_checkpoint_size,
    "int8_state_dict_size_mb": int8_state_size,
    "int8_full_model_size_mb": int8_model_size,

    "training_time_hours": total_training_time / 3600,

    "quantized_operator_references": quantized_operator_count

}

with open(
    RESULT_DIR / "int8_qat_results.json",
    "w"
) as f:

    json.dump(final_results, f, indent=4)

with open(
    RESULT_DIR / "int8_qat_results.csv",
    "w",
    newline=""
) as f:

    writer = csv.DictWriter(
        f,
        fieldnames=final_results.keys()
    )

    writer.writeheader()
    writer.writerow(final_results)


print("\n" + "=" * 65)
print("INT8 QAT EXPERIMENT COMPLETED")
print("=" * 65)

print("Best checkpoint:", CHECKPOINT_DIR / "best_int8_qat.pth")
print("Latest checkpoint:", CHECKPOINT_DIR / "latest_int8_qat.pth")
print("Training history:", LOG_DIR / "training_history.csv")
print("Results:", RESULT_DIR / "int8_qat_results.csv")
