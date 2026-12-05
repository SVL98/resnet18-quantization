
import os
import csv
import json
import time
import copy
import random
from pathlib import Path

import numpy as np
from PIL import Image

import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.data import Dataset, DataLoader
from torchvision import transforms

from torch.ao.quantization import (
    get_default_qat_qconfig,
    QConfigMapping,
    prepare_qat_fx,
    convert_fx,
    disable_observer,
    enable_observer
)


# ============================================================
# 1. CONFIGURATION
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
    "quantization_backend": "x86",
    "weight_quantization": "INT8 symmetric per-channel",
    "activation_quantization": "INT8 per-tensor affine",
    "observer_freeze_epoch": 15,
    "seed": 42
}

with open(EXPERIMENT_DIR / "qat_config.json", "w") as f:
    json.dump(CONFIG, f, indent=4)


# ============================================================
# 2. REPRODUCIBILITY
# ============================================================

SEED = CONFIG["seed"]

random.seed(SEED)
np.random.seed(SEED)
torch.manual_seed(SEED)
torch.cuda.manual_seed_all(SEED)

torch.backends.cudnn.benchmark = True

if not torch.cuda.is_available():
    raise RuntimeError("CUDA is not available. GPU QAT training cannot start.")

DEVICE = torch.device("cuda")

print("=" * 65)
print("INT8 QUANTIZATION-AWARE TRAINING")
print("=" * 65)

print("PyTorch version:", torch.__version__)
print("Device:", torch.cuda.get_device_name(0))
print("CUDA available:", torch.cuda.is_available())


# ============================================================
# 3. RESNET18 SMALL-STEM ARCHITECTURE
# ============================================================

class BasicBlock(nn.Module):

    expansion = 1

    def __init__(self, in_channels, out_channels, stride=1):

        super().__init__()

        self.conv1 = nn.Conv2d(
            in_channels,
            out_channels,
            kernel_size=3,
            stride=stride,
            padding=1,
            bias=False
        )

        self.bn1 = nn.BatchNorm2d(out_channels)
        self.relu = nn.ReLU(inplace=True)

        self.conv2 = nn.Conv2d(
            out_channels,
            out_channels,
            kernel_size=3,
            stride=1,
            padding=1,
            bias=False
        )

        self.bn2 = nn.BatchNorm2d(out_channels)

        self.shortcut = nn.Sequential()

        if stride != 1 or in_channels != out_channels:

            self.shortcut = nn.Sequential(

                nn.Conv2d(
                    in_channels,
                    out_channels,
                    kernel_size=1,
                    stride=stride,
                    bias=False
                ),

                nn.BatchNorm2d(out_channels)
            )

    def forward(self, x):

        identity = self.shortcut(x)

        out = self.conv1(x)
        out = self.bn1(out)
        out = self.relu(out)

        out = self.conv2(out)
        out = self.bn2(out)

        out += identity
        out = self.relu(out)

        return out


class ResNet18SmallStem(nn.Module):

    def __init__(self, num_classes=200):

        super().__init__()

        self.in_channels = 64

        self.conv1 = nn.Conv2d(
            3,
            64,
            kernel_size=3,
            stride=1,
            padding=1,
            bias=False
        )

        self.bn1 = nn.BatchNorm2d(64)
        self.relu = nn.ReLU(inplace=True)

        self.layer1 = self.make_layer(
            64, blocks=2, stride=1
        )

        self.layer2 = self.make_layer(
            128, blocks=2, stride=2
        )

        self.layer3 = self.make_layer(
            256, blocks=2, stride=2
        )

        self.layer4 = self.make_layer(
            512, blocks=2, stride=2
        )

        self.avgpool = nn.AdaptiveAvgPool2d((1, 1))

        self.fc = nn.Linear(512, num_classes)

        self._initialize_weights()

    def make_layer(self, out_channels, blocks, stride):

        layers = [
            BasicBlock(
                self.in_channels,
                out_channels,
                stride
            )
        ]

        self.in_channels = out_channels

        for _ in range(1, blocks):

            layers.append(
                BasicBlock(
                    self.in_channels,
                    out_channels
                )
            )

        return nn.Sequential(*layers)

    def _initialize_weights(self):

        for module in self.modules():

            if isinstance(module, nn.Conv2d):

                nn.init.kaiming_normal_(
                    module.weight,
                    mode="fan_out",
                    nonlinearity="relu"
                )

            elif isinstance(module, nn.BatchNorm2d):

                nn.init.constant_(module.weight, 1)
                nn.init.constant_(module.bias, 0)

            elif isinstance(module, nn.Linear):

                nn.init.normal_(module.weight, 0, 0.01)
                nn.init.constant_(module.bias, 0)

    def forward(self, x):

        x = self.conv1(x)
        x = self.bn1(x)
        x = self.relu(x)

        x = self.layer1(x)
        x = self.layer2(x)
        x = self.layer3(x)
        x = self.layer4(x)

        x = self.avgpool(x)
        x = torch.flatten(x, 1)

        x = self.fc(x)

        return x


def resnet18_small_stem(num_classes=200):

    return ResNet18SmallStem(num_classes=num_classes)


# ============================================================
# 4. TINY IMAGENET DATASET
# ============================================================

class TinyImageNetDataset(Dataset):

    def __init__(self, root, split="train", transform=None):

        self.root = Path(root)
        self.split = split
        self.transform = transform

        wnids_path = self.root / "wnids.txt"

        with open(wnids_path, "r") as f:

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

            image_dir = val_dir / "images"

            annotation_file = (
                val_dir / "val_annotations.txt"
            )

            with open(annotation_file, "r") as f:

                for line in f:

                    parts = line.strip().split("\t")

                    image_name = parts[0]
                    class_id = parts[1]

                    if class_id not in self.class_to_idx:

                        raise ValueError(
                            f"Unknown validation class: {class_id}"
                        )

                    image_path = image_dir / image_name

                    label = self.class_to_idx[class_id]

                    self.samples.append(
                        (image_path, label)
                    )

        else:

            raise ValueError(
                "split must be either train or val"
            )

        print(
            f"{split} dataset loaded: "
            f"{len(self.samples)} images"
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
# 5. DATA TRANSFORMS AND DATALOADERS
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
    root=DATA_ROOT,
    split="train",
    transform=train_transform
)

val_dataset = TinyImageNetDataset(
    root=DATA_ROOT,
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


print("\nTraining images:", len(train_dataset))
print("Validation images:", len(val_dataset))
print("Classes:", len(train_dataset.classes))


# ============================================================
# 6. LOAD PRETRAINED FP32 CHECKPOINT
# ============================================================

if not FP32_CHECKPOINT.exists():

    raise FileNotFoundError(
        f"FP32 checkpoint not found: {FP32_CHECKPOINT}"
    )


fp32_model = resnet18_small_stem(num_classes=200)

checkpoint = torch.load(
    FP32_CHECKPOINT,
    map_location="cpu",
    weights_only=False
)

fp32_model.load_state_dict(
    checkpoint["model_state_dict"],
    strict=True
)

print("\nFP32 checkpoint loaded successfully.")

print(
    "Checkpoint epoch:",
    checkpoint.get("epoch", "Unknown")
)

print(
    "Checkpoint best accuracy:",
    checkpoint.get("best_accuracy", "Unknown")
)

total_parameters = sum(
    p.numel()
    for p in fp32_model.parameters()
)

print("Total parameters:", total_parameters)

fp32_model = fp32_model.to(DEVICE)


# ============================================================
# 7. EVALUATION FUNCTION
# ============================================================

criterion = nn.CrossEntropyLoss()


@torch.no_grad()
def evaluate(model, loader, device):

    model.eval()

    total_loss = 0.0
    total_correct1 = 0
    total_correct5 = 0
    total_samples = 0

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

        _, predicted = outputs.topk(5, dim=1)

        correct = predicted.eq(
            labels.view(-1, 1)
        )

        total_correct1 += correct[:, :1].sum().item()

        total_correct5 += correct.sum().item()

        total_samples += batch_size

    avg_loss = total_loss / total_samples

    top1 = 100.0 * total_correct1 / total_samples

    top5 = 100.0 * total_correct5 / total_samples

    return avg_loss, top1, top5


# ============================================================
# 8. FP32 BASELINE EVALUATION
# ============================================================

print("\n" + "=" * 65)
print("FP32 BASELINE EVALUATION")
print("=" * 65)

fp32_loss, fp32_top1, fp32_top5 = evaluate(
    fp32_model,
    val_loader,
    DEVICE
)

print(f"FP32 Validation Loss: {fp32_loss:.4f}")
print(f"FP32 Top-1 Accuracy:  {fp32_top1:.2f}%")
print(f"FP32 Top-5 Accuracy:  {fp32_top5:.2f}%")


# ============================================================
# 9. PREPARE MODEL FOR INT8 QAT
# ============================================================

print("\n" + "=" * 65)
print("PREPARING MODEL FOR INT8 QAT")
print("=" * 65)


if "x86" not in torch.backends.quantized.supported_engines:

    raise RuntimeError(
        "x86 quantization backend is unavailable. "
        f"Supported engines: "
        f"{torch.backends.quantized.supported_engines}"
    )


torch.backends.quantized.engine = "x86"

fp32_model = fp32_model.cpu()
fp32_model.train()


# Default x86 QAT configuration:
# INT8 activations: per-tensor affine
# INT8 weights: per-channel symmetric

qat_qconfig = get_default_qat_qconfig("x86")

qconfig_mapping = (
    QConfigMapping()
    .set_global(qat_qconfig)
)

example_inputs = (
    torch.randn(1, 3, 64, 64),
)


qat_model = prepare_qat_fx(
    fp32_model,
    qconfig_mapping,
    example_inputs
)

qat_model = qat_model.to(DEVICE)
qat_model.train()

print("QAT preparation completed.")

print(
    "QAT model prepared on:",
    next(qat_model.parameters()).device
)


# ============================================================
# 10. OPTIMIZER AND LEARNING RATE SCHEDULER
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
# 11. QAT VALIDATION
# ============================================================

@torch.no_grad()
def evaluate_qat(model, loader, device, observers_frozen):

    model.eval()

    # Prevent validation data from changing
    # the observer statistics.

    disable_observer(model)

    metrics = evaluate(model, loader, device)

    # Restore observer behavior only if observers
    # have not been permanently frozen.

    if not observers_frozen:

        enable_observer(model)

    return metrics


# ============================================================
# 12. TRAINING FUNCTION
# ============================================================

def state_dict_to_cpu(model):

    return {
        key: value.detach().cpu().clone()
        for key, value in model.state_dict().items()
    }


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
                f"    Batch [{batch_index + 1}/"
                f"{len(loader)}] "
                f"Loss: {loss.item():.4f}"
            )

    epoch_loss = running_loss / total

    epoch_accuracy = 100.0 * correct / total

    return epoch_loss, epoch_accuracy


# ============================================================
# 13. QAT TRAINING LOOP
# ============================================================

print("\n" + "=" * 65)
print("STARTING INT8 QAT TRAINING")
print("=" * 65)

best_accuracy = -1.0
best_epoch = -1

best_state = None

observers_frozen = False

history = []

start_training_time = time.time()

freeze_epoch = CONFIG["observer_freeze_epoch"]

for epoch in range(1, CONFIG["epochs"] + 1):

    epoch_start = time.time()

    current_lr = optimizer.param_groups[0]["lr"]

    print("\n" + "-" * 65)

    print(
        f"Epoch [{epoch}/{CONFIG['epochs']}] "
        f"Learning Rate: {current_lr:.7f}"
    )

    # ---------------- Training ----------------

    train_loss, train_accuracy = train_one_epoch(
        qat_model,
        train_loader,
        optimizer,
        DEVICE
    )

    # Freeze activation/weight observers after
    # the configured training epoch.

    if epoch == freeze_epoch:

        disable_observer(qat_model)

        observers_frozen = True

        print("\nQAT observers have been frozen.")

    # ---------------- Validation ----------------

    val_loss, val_top1, val_top5 = evaluate_qat(
        qat_model,
        val_loader,
        DEVICE,
        observers_frozen
    )

    scheduler.step()

    epoch_time = time.time() - epoch_start

    print("\nEpoch Results")

    print(f"Train Loss:      {train_loss:.4f}")
    print(f"Train Accuracy:  {train_accuracy:.2f}%")
    print(f"Val Loss:        {val_loss:.4f}")
    print(f"Val Top-1:       {val_top1:.2f}%")
    print(f"Val Top-5:       {val_top5:.2f}%")
    print(f"Epoch Time:      {epoch_time / 60:.2f} minutes")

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

    # ---------------- Best Checkpoint ----------------

    if val_top1 > best_accuracy:

        best_accuracy = val_top1
        best_epoch = epoch

        best_state = state_dict_to_cpu(qat_model)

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
            f"\nBest QAT checkpoint saved. "
            f"Top-1: {best_accuracy:.2f}%"
        )

    # ---------------- Latest Checkpoint ----------------

    torch.save(
        {
            "epoch": epoch,
            "model_state_dict": state_dict_to_cpu(qat_model),
            "optimizer_state_dict": optimizer.state_dict(),
            "scheduler_state_dict": scheduler.state_dict(),
            "best_accuracy": best_accuracy,
            "config": CONFIG
        },
        CHECKPOINT_DIR / "latest_int8_qat.pth"
    )

    # ---------------- Save History ----------------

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


total_training_time = time.time() - start_training_time


# ============================================================
# 14. RESTORE BEST QAT MODEL
# ============================================================

print("\n" + "=" * 65)
print("RESTORING BEST QAT MODEL")
print("=" * 65)

if best_state is None:

    raise RuntimeError("No valid QAT checkpoint was produced.")

qat_model.load_state_dict(best_state)

qat_model.eval()

print("Best epoch:", best_epoch)
print(f"Best QAT Top-1: {best_accuracy:.2f}%")


# ============================================================
# 15. CONVERT QAT MODEL TO INT8
# ============================================================

print("\n" + "=" * 65)
print("CONVERTING QAT MODEL TO INT8")
print("=" * 65)

# Conversion and quantized inference will be on CPU.

qat_model = qat_model.cpu()
qat_model.eval()

disable_observer(qat_model)

int8_model = convert_fx(qat_model)

int8_model.eval()

print("INT8 conversion completed.")

print(
    "Converted model device:",
    next(int8_model.parameters(), torch.empty(0)).device
)


# ============================================================
# 16. VERIFY QUANTIZED OPERATORS
# ============================================================

print("\nQuantized modules:")

quantized_module_count = 0

for name, module in int8_model.named_modules():

    module_type = type(module)

    if (
        "quantized" in module_type.__module__.lower()
        or "quantized" in module_type.__name__.lower()
    ):

        print(name, ":", module_type)

        quantized_module_count += 1


print(
    "\nNumber of explicitly quantized modules:",
    quantized_module_count
)


# ============================================================
# 17. EVALUATE CONVERTED INT8 MODEL
# ============================================================

print("\n" + "=" * 65)
print("EVALUATING CONVERTED INT8 MODEL")
print("=" * 65)

# CPU dataloader for CPU quantized inference.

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

print(f"INT8 Validation Loss: {int8_loss:.4f}")
print(f"INT8 Top-1 Accuracy:  {int8_top1:.2f}%")
print(f"INT8 Top-5 Accuracy:  {int8_top5:.2f}%")


# ============================================================
# 18. SAVE CONVERTED MODEL
# ============================================================

converted_state_path = (
    CHECKPOINT_DIR / "int8_qat_state_dict.pth"
)

torch.save(
    int8_model.state_dict(),
    converted_state_path
)

converted_model_path = (
    CHECKPOINT_DIR / "int8_qat_model.pth"
)

try:

    torch.save(
        int8_model,
        converted_model_path
    )

    print(
        "Converted model saved:",
        converted_model_path
    )

except Exception as error:

    print(
        "Full converted-model serialization failed:",
        str(error)
    )

    print(
        "The converted state_dict and best QAT checkpoint "
        "are still available."
    )


# ============================================================
# 19. MODEL SIZE
# ============================================================

def get_file_size_mb(path):

    if path.exists():

        return path.stat().st_size / (1024 ** 2)

    return None


qat_checkpoint_size = get_file_size_mb(
    CHECKPOINT_DIR / "best_int8_qat.pth"
)

int8_state_size = get_file_size_mb(
    converted_state_path
)

int8_model_size = get_file_size_mb(
    converted_model_path
)


# ============================================================
# 20. FINAL COMPARISON
# ============================================================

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

top1_drop = fp32_top1 - int8_top1
top5_drop = fp32_top5 - int8_top5

print("\nAccuracy Degradation")

print(f"Top-1 degradation: {top1_drop:.2f} percentage points")
print(f"Top-5 degradation: {top5_drop:.2f} percentage points")

print("\nCheckpoint and Model Sizes")

print(f"Best QAT checkpoint: {qat_checkpoint_size:.2f} MB")
print(f"INT8 state_dict:     {int8_state_size:.2f} MB")

if int8_model_size is not None:

    print(f"Full INT8 model:     {int8_model_size:.2f} MB")


print("\nTraining Time")

print(
    f"Total QAT training time: "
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
    "fp32_validation_loss": fp32_loss,

    "qat_top1": best_accuracy,
    "qat_best_epoch": best_epoch,

    "int8_qat_top1": int8_top1,
    "int8_qat_top5": int8_top5,
    "int8_qat_validation_loss": int8_loss,

    "top1_degradation": top1_drop,
    "top5_degradation": top5_drop,

    "qat_checkpoint_size_mb": qat_checkpoint_size,
    "int8_state_dict_size_mb": int8_state_size,
    "int8_full_model_size_mb": int8_model_size,

    "training_time_hours": total_training_time / 3600,

    "quantized_module_count": quantized_module_count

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
print("Final results:", RESULT_DIR / "int8_qat_results.csv")
