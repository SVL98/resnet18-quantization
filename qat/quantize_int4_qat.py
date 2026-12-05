
import argparse
import csv
import hashlib
import json
import random
import time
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
    QConfig,
    QConfigMapping,
    FakeQuantize,
    MovingAverageMinMaxObserver,
    MovingAveragePerChannelMinMaxObserver,
    disable_observer,
    enable_observer,
)
from torch.ao.quantization.quantize_fx import prepare_qat_fx


# ============================================================
# 1. ARGUMENTS AND EXPERIMENT CONFIGURATION
# ============================================================

parser = argparse.ArgumentParser(
    description="Fake-quantization QAT for INT4, INT3, or INT2."
)
parser.add_argument(
    "--bits",
    type=int,
    choices=[2, 3, 4],
    required=True,
    help="Weight and activation bit width: 2, 3, or 4.",
)
args = parser.parse_args()
BITS = args.bits

PROJECT_DIR = Path(__file__).resolve().parent
DATA_ROOT = PROJECT_DIR / "data" / "tiny-imagenet-200"
FP32_CHECKPOINT = (
    PROJECT_DIR / "checkpoints" / "baseline" / "best_resnet18.pth"
)

# INT4 overwrites the previous INT4 experiment outputs.
# INT3 and INT2 use separate directories.
CHECKPOINT_DIR = PROJECT_DIR / "checkpoints" / "qat" / f"int{BITS}"
LOG_DIR = PROJECT_DIR / "logs" / "qat" / f"int{BITS}"
EXPERIMENT_DIR = PROJECT_DIR / "experiments" / "qat" / f"int{BITS}"
RESULT_DIR = PROJECT_DIR / "results" / "qat" / f"int{BITS}"

for directory in (CHECKPOINT_DIR, LOG_DIR, EXPERIMENT_DIR, RESULT_DIR):
    directory.mkdir(parents=True, exist_ok=True)

# Signed symmetric weight ranges.
WEIGHT_RANGES = {
    4: (-7, 7),
    3: (-3, 3),
    2: (-1, 1),
}

WEIGHT_QMIN, WEIGHT_QMAX = WEIGHT_RANGES[BITS]

# Unsigned affine activation ranges.
ACTIVATION_QMIN = 0
ACTIVATION_QMAX = (2 ** BITS) - 1

CONFIG = {
    "experiment": f"INT{BITS} QAT fake quantization",
    "architecture": "ResNet18SmallStem",
    "dataset": "Tiny ImageNet-200",
    "image_size": 64,
    "num_classes": 200,
    "weight_bits": BITS,
    "weight_quant_min": WEIGHT_QMIN,
    "weight_quant_max": WEIGHT_QMAX,
    "weight_qscheme": "per_channel_symmetric",
    "activation_bits": BITS,
    "activation_quant_min": ACTIVATION_QMIN,
    "activation_quant_max": ACTIVATION_QMAX,
    "activation_qscheme": "per_tensor_affine",
    "epochs": 20,
    "batch_size": 128,
    "learning_rate": 0.001,
    "momentum": 0.9,
    "weight_decay": 0.0005,
    "num_workers": 4,
    "scheduler": "CosineAnnealingLR",
    "backend": "x86",
    "observer_freeze_epoch": 15,
    "seed": 42,
    "execution_type": "FP32 operators with low-bit fake quantization",
    "native_low_bit_execution": False,
}

with open(EXPERIMENT_DIR / f"int{BITS}_qat_config.json", "w") as f:
    json.dump(CONFIG, f, indent=4)


# ============================================================
# 2. REPRODUCIBILITY AND DEVICE
# ============================================================

SEED = CONFIG["seed"]


def seed_everything(seed):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)

    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)

    torch.backends.cudnn.benchmark = False
    torch.backends.cudnn.deterministic = True
    torch.use_deterministic_algorithms(True, warn_only=True)


def seed_worker(worker_id):
    worker_seed = torch.initial_seed() % (2 ** 32)
    np.random.seed(worker_seed)
    random.seed(worker_seed)


def sha256_file(path):
    digest = hashlib.sha256()

    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1024 * 1024), b""):
            digest.update(chunk)

    return digest.hexdigest()


seed_everything(SEED)

if not torch.cuda.is_available():
    raise RuntimeError("CUDA is unavailable. This experiment expects a CUDA GPU.")

DEVICE = torch.device("cuda")

if "x86" not in torch.backends.quantized.supported_engines:
    raise RuntimeError(
        f"x86 quantization backend unavailable: "
        f"{torch.backends.quantized.supported_engines}"
    )

torch.backends.quantized.engine = "x86"

print("=" * 76)
print(f"INT{BITS} QUANTIZATION-AWARE TRAINING")
print("=" * 76)
print("PyTorch:", torch.__version__)
print("GPU:", torch.cuda.get_device_name(0))
print("CUDA:", torch.version.cuda)
print("Device:", DEVICE)
print("FP32 checkpoint:", FP32_CHECKPOINT)
print("Weight range:", (WEIGHT_QMIN, WEIGHT_QMAX))
print("Activation range:", (ACTIVATION_QMIN, ACTIVATION_QMAX))
print("Epochs:", CONFIG["epochs"])
print("Batch size:", CONFIG["batch_size"])
print("Seed:", SEED)


# Model architecture imported from models/small_stem_resnet18.py

# ============================================================
# 4. TINY IMAGENET DATASET
# ============================================================

class TinyImageNetDataset(Dataset):

    def __init__(self, root, split="train", transform=None):

        self.root = Path(root)
        self.split = split
        self.transform = transform

        with open(self.root / "wnids.txt") as f:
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

                image_dir = train_dir / class_id / "images"

                for image_path in sorted(image_dir.glob("*.JPEG")):
                    self.samples.append(
                        (
                            image_path,
                            self.class_to_idx[class_id],
                        )
                    )

        elif split == "val":

            val_dir = self.root / "val"
            annotation_file = val_dir / "val_annotations.txt"
            image_dir = val_dir / "images"

            with open(annotation_file) as f:

                for line in f:

                    parts = line.strip().split("\t")
                    image_name, class_id = parts[0], parts[1]

                    if class_id not in self.class_to_idx:
                        raise ValueError(
                            f"Unknown validation class: {class_id}"
                        )

                    self.samples.append(
                        (
                            image_dir / image_name,
                            self.class_to_idx[class_id],
                        )
                    )

        else:
            raise ValueError("split must be 'train' or 'val'")

        print(
            f"{split} dataset loaded: {len(self.samples)} images"
        )

    def __len__(self):
        return len(self.samples)

    def __getitem__(self, index):

        image_path, label = self.samples[index]

        with Image.open(image_path) as image:

            image = image.convert("RGB")

            if self.transform is not None:
                image = self.transform(image)

        return image, label


# ============================================================
# 5. DATA PREPROCESSING AND LOADERS
# ============================================================

train_transform = transforms.Compose([
    transforms.RandomCrop(64, padding=4),
    transforms.RandomHorizontalFlip(),
    transforms.ToTensor(),
    transforms.Normalize(
        mean=(0.4802, 0.4481, 0.3975),
        std=(0.2302, 0.2265, 0.2262),
    ),
])

val_transform = transforms.Compose([
    transforms.ToTensor(),
    transforms.Normalize(
        mean=(0.4802, 0.4481, 0.3975),
        std=(0.2302, 0.2265, 0.2262),
    ),
])

train_dataset = TinyImageNetDataset(
    DATA_ROOT,
    split="train",
    transform=train_transform,
)

val_dataset = TinyImageNetDataset(
    DATA_ROOT,
    split="val",
    transform=val_transform,
)

loader_generator = torch.Generator()
loader_generator.manual_seed(SEED)

train_loader = DataLoader(
    train_dataset,
    batch_size=CONFIG["batch_size"],
    shuffle=True,
    num_workers=CONFIG["num_workers"],
    pin_memory=True,
    drop_last=False,
    worker_init_fn=seed_worker,
    generator=loader_generator,
    persistent_workers=(CONFIG["num_workers"] > 0),
)

val_loader = DataLoader(
    val_dataset,
    batch_size=CONFIG["batch_size"],
    shuffle=False,
    num_workers=CONFIG["num_workers"],
    pin_memory=True,
    drop_last=False,
    worker_init_fn=seed_worker,
    persistent_workers=(CONFIG["num_workers"] > 0),
)

print("Training samples:", len(train_dataset))
print("Validation samples:", len(val_dataset))
print("Classes:", len(train_dataset.classes))


# ============================================================
# 6. CUSTOM LOW-BIT FAKE-QUANTIZATION CONFIGURATION
# ============================================================

activation_fake_quant = FakeQuantize.with_args(
    observer=MovingAverageMinMaxObserver,
    quant_min=ACTIVATION_QMIN,
    quant_max=ACTIVATION_QMAX,
    dtype=torch.quint8,
    qscheme=torch.per_tensor_affine,
    reduce_range=False,
)

weight_fake_quant = FakeQuantize.with_args(
    observer=MovingAveragePerChannelMinMaxObserver,
    quant_min=WEIGHT_QMIN,
    quant_max=WEIGHT_QMAX,
    dtype=torch.qint8,
    qscheme=torch.per_channel_symmetric,
    ch_axis=0,
    reduce_range=False,
)

low_bit_qconfig = QConfig(
    activation=activation_fake_quant,
    weight=weight_fake_quant,
)

qconfig_mapping = QConfigMapping().set_global(low_bit_qconfig)

print(f"\nINT{BITS} QAT configuration:")
print(f"Weight range: [{WEIGHT_QMIN}, {WEIGHT_QMAX}]")
print(
    f"Activation range: "
    f"[{ACTIVATION_QMIN}, {ACTIVATION_QMAX}]"
)
print("Weight scheme: per-channel symmetric")
print("Activation scheme: per-tensor affine")


# ============================================================
# 7. LOAD THE COMMON FP32 CHECKPOINT
# ============================================================

if not FP32_CHECKPOINT.exists():
    raise FileNotFoundError(
        f"FP32 checkpoint not found: {FP32_CHECKPOINT}"
    )

model = ResNet18SmallStem(
    num_classes=CONFIG["num_classes"]
)

fp32_checkpoint = torch.load(
    FP32_CHECKPOINT,
    map_location="cpu",
    weights_only=False,
)

if "model_state_dict" not in fp32_checkpoint:
    raise KeyError(
        "Expected 'model_state_dict' in the FP32 checkpoint."
    )

model.load_state_dict(
    fp32_checkpoint["model_state_dict"],
    strict=True,
)

print("\nCommon FP32 checkpoint loaded.")
print(
    "FP32 checkpoint epoch:",
    fp32_checkpoint.get("epoch"),
)
print(
    "FP32 checkpoint best accuracy:",
    fp32_checkpoint.get("best_accuracy"),
)

parameter_count = sum(
    p.numel()
    for p in model.parameters()
)

print("Model parameters:", parameter_count)


# ============================================================
# 8. EVALUATION FUNCTION
# ============================================================

criterion = nn.CrossEntropyLoss()


@torch.inference_mode()
def evaluate(model_to_evaluate, loader, device):

    model_to_evaluate.eval()

    total_loss = 0.0
    top1_correct = 0
    top5_correct = 0
    total = 0

    for images, labels in loader:

        images = images.to(
            device,
            non_blocking=True,
        )

        labels = labels.to(
            device,
            non_blocking=True,
        )

        outputs = model_to_evaluate(images)
        loss = criterion(outputs, labels)

        batch_size = labels.size(0)

        total_loss += loss.item() * batch_size

        predictions = outputs.topk(5, dim=1).indices
        matches = predictions.eq(labels.view(-1, 1))

        top1_correct += matches[:, :1].sum().item()
        top5_correct += matches.sum().item()

        total += batch_size

    return (
        total_loss / total,
        100.0 * top1_correct / total,
        100.0 * top5_correct / total,
    )


# ============================================================
# 9. EVALUATE FP32 BASELINE
# ============================================================

print("\n" + "=" * 76)
print("FP32 BASELINE EVALUATION")
print("=" * 76)

model = model.to(DEVICE)

fp32_loss, fp32_top1, fp32_top5 = evaluate(
    model,
    val_loader,
    DEVICE,
)

print(f"FP32 loss: {fp32_loss:.4f}")
print(f"FP32 Top-1: {fp32_top1:.2f}%")
print(f"FP32 Top-5: {fp32_top5:.2f}%")


# ============================================================
# 10. PREPARE FX QAT MODEL
# ============================================================

print("\n" + "=" * 76)
print(f"PREPARING INT{BITS} FX QAT MODEL")
print("=" * 76)

model = model.cpu()
model.train()

example_inputs = (
    torch.randn(1, 3, 64, 64),
)

qat_model = prepare_qat_fx(
    model,
    qconfig_mapping,
    example_inputs,
)

qat_model = qat_model.to(DEVICE)

print("FX QAT preparation successful.")
print(
    "QAT device:",
    next(qat_model.parameters()).device,
)

range_counts = {}

for module in qat_model.modules():

    if hasattr(module, "quant_min") and hasattr(module, "quant_max"):

        quant_range = (
            int(module.quant_min),
            int(module.quant_max),
        )

        range_counts[quant_range] = (
            range_counts.get(quant_range, 0) + 1
        )

print("\nFake-quant range inspection:")

for quant_range, count in sorted(range_counts.items()):
    print(f"Range {quant_range}: {count} modules")

if (WEIGHT_QMIN, WEIGHT_QMAX) not in range_counts:
    raise RuntimeError(
        f"Expected weight fake-quant range "
        f"{(WEIGHT_QMIN, WEIGHT_QMAX)} was not inserted."
    )

if (ACTIVATION_QMIN, ACTIVATION_QMAX) not in range_counts:
    raise RuntimeError(
        f"Expected activation fake-quant range "
        f"{(ACTIVATION_QMIN, ACTIVATION_QMAX)} was not inserted."
    )


# ============================================================
# 11. OPTIMIZER AND SCHEDULER
# ============================================================

optimizer = optim.SGD(
    qat_model.parameters(),
    lr=CONFIG["learning_rate"],
    momentum=CONFIG["momentum"],
    weight_decay=CONFIG["weight_decay"],
)

scheduler = optim.lr_scheduler.CosineAnnealingLR(
    optimizer,
    T_max=CONFIG["epochs"],
)


# ============================================================
# 12. TRAINING FUNCTION
# ============================================================

def train_one_epoch(
    model_to_train,
    loader,
    optimizer,
    device,
):

    model_to_train.train()

    running_loss = 0.0
    correct = 0
    total = 0

    for batch_index, (images, labels) in enumerate(loader):

        images = images.to(
            device,
            non_blocking=True,
        )

        labels = labels.to(
            device,
            non_blocking=True,
        )

        optimizer.zero_grad(set_to_none=True)

        outputs = model_to_train(images)
        loss = criterion(outputs, labels)

        loss.backward()
        optimizer.step()

        batch_size = labels.size(0)

        running_loss += loss.item() * batch_size

        correct += (
            outputs.argmax(dim=1)
            .eq(labels)
            .sum()
            .item()
        )

        total += batch_size

        if (batch_index + 1) % 100 == 0:
            print(
                f"Batch [{batch_index + 1}/{len(loader)}] "
                f"Loss: {loss.item():.4f}"
            )

    return (
        running_loss / total,
        100.0 * correct / total,
    )


# ============================================================
# 13. CHECKPOINT AND LOGGING HELPERS
# ============================================================

def get_cpu_state_dict(model_to_save):

    return {
        key: value.detach().cpu().clone()
        for key, value in model_to_save.state_dict().items()
    }


def save_history(history):

    if not history:
        return

    with open(
        LOG_DIR / "training_history.csv",
        "w",
        newline="",
    ) as f:

        writer = csv.DictWriter(
            f,
            fieldnames=history[0].keys(),
        )

        writer.writeheader()
        writer.writerows(history)


# ============================================================
# 14. QAT TRAINING LOOP
# ============================================================

print("\n" + "=" * 76)
print(f"STARTING INT{BITS} QAT TRAINING")
print("=" * 76)

best_accuracy = -1.0
best_epoch = -1
history = []
observers_frozen = False

start_time = time.time()

best_checkpoint_path = (
    CHECKPOINT_DIR / f"best_int{BITS}_qat.pth"
)

latest_checkpoint_path = (
    CHECKPOINT_DIR / f"latest_int{BITS}_qat.pth"
)

for epoch in range(1, CONFIG["epochs"] + 1):

    epoch_start = time.time()

    current_lr = optimizer.param_groups[0]["lr"]

    print("\n" + "-" * 76)
    print(
        f"Epoch [{epoch}/{CONFIG['epochs']}] "
        f"LR: {current_lr:.7f}"
    )

    train_loss, train_accuracy = train_one_epoch(
        qat_model,
        train_loader,
        optimizer,
        DEVICE,
    )

    # Freeze observer statistics at the configured epoch.
    if (
        epoch == CONFIG["observer_freeze_epoch"]
        and not observers_frozen
    ):

        disable_observer(qat_model)
        observers_frozen = True

        print(f"INT{BITS} quantization observers frozen.")

    # Validation must not update observer statistics.
    qat_model.eval()
    disable_observer(qat_model)

    val_loss, val_top1, val_top5 = evaluate(
        qat_model,
        val_loader,
        DEVICE,
    )

    # Re-enable observers for the next training epoch.
    if not observers_frozen:
        enable_observer(qat_model)

    scheduler.step()

    epoch_time = time.time() - epoch_start

    print("\nEpoch results")
    print(f"Train loss: {train_loss:.4f}")
    print(f"Train accuracy: {train_accuracy:.2f}%")
    print(f"Validation loss: {val_loss:.4f}")
    print(f"Validation Top-1: {val_top1:.2f}%")
    print(f"Validation Top-5: {val_top5:.2f}%")
    print(f"Epoch time: {epoch_time / 60:.2f} minutes")

    history.append({
        "epoch": epoch,
        "learning_rate": current_lr,
        "train_loss": train_loss,
        "train_accuracy": train_accuracy,
        "val_loss": val_loss,
        "val_top1": val_top1,
        "val_top5": val_top5,
        "epoch_time_seconds": epoch_time,
    })

    save_history(history)

    # Save the best validation checkpoint.
    if val_top1 > best_accuracy:

        best_accuracy = val_top1
        best_epoch = epoch

        best_state = get_cpu_state_dict(qat_model)

        torch.save(
            {
                "epoch": best_epoch,
                "model_state_dict": best_state,
                "best_accuracy": best_accuracy,
                "config": CONFIG,
                "fp32_checkpoint": str(FP32_CHECKPOINT),
                "fp32_checkpoint_sha256": sha256_file(
                    FP32_CHECKPOINT
                ),
            },
            best_checkpoint_path,
        )

        print(
            f"Best INT{BITS} QAT checkpoint saved: "
            f"{best_accuracy:.2f}%"
        )

    # Save latest checkpoint after every epoch.
    torch.save(
        {
            "epoch": epoch,
            "model_state_dict": get_cpu_state_dict(qat_model),
            "optimizer_state_dict": optimizer.state_dict(),
            "scheduler_state_dict": scheduler.state_dict(),
            "best_accuracy": best_accuracy,
            "config": CONFIG,
        },
        latest_checkpoint_path,
    )


total_training_time = time.time() - start_time


# ============================================================
# 15. RESTORE THE SAVED BEST CHECKPOINT FROM DISK
# ============================================================

print("\n" + "=" * 76)
print(f"RESTORING SAVED INT{BITS} QAT CHECKPOINT FROM DISK")
print("=" * 76)

if not best_checkpoint_path.exists():
    raise RuntimeError("Best checkpoint was not created.")

saved_checkpoint = torch.load(
    best_checkpoint_path,
    map_location="cpu",
    weights_only=False,
)

if saved_checkpoint["epoch"] != best_epoch:
    raise RuntimeError(
        "Saved best epoch does not match in-memory best epoch."
    )

qat_model.load_state_dict(
    saved_checkpoint["model_state_dict"],
    strict=True,
)

qat_model = qat_model.to(DEVICE)
qat_model.eval()

disable_observer(qat_model)

print("Restored epoch:", saved_checkpoint["epoch"])
print(
    "Saved best validation Top-1:",
    saved_checkpoint["best_accuracy"],
)


# ============================================================
# 16. FINAL EVALUATION AND REPRODUCIBILITY CHECK
# ============================================================

print("\n" + "=" * 76)
print(f"FINAL INT{BITS} QAT EVALUATION — PASS 1")
print("=" * 76)

final_loss_1, final_top1_1, final_top5_1 = evaluate(
    qat_model,
    val_loader,
    DEVICE,
)

print("\n" + "=" * 76)
print(f"FINAL INT{BITS} QAT EVALUATION — PASS 2")
print("=" * 76)

final_loss_2, final_top1_2, final_top5_2 = evaluate(
    qat_model,
    val_loader,
    DEVICE,
)

print("\nReproducibility check:")
print(f"Pass 1 Top-1: {final_top1_1:.4f}%")
print(f"Pass 2 Top-1: {final_top1_2:.4f}%")
print(f"Pass 1 Top-5: {final_top5_1:.4f}%")
print(f"Pass 2 Top-5: {final_top5_2:.4f}%")

repeat_top1_difference = abs(
    final_top1_1 - final_top1_2
)

repeat_top5_difference = abs(
    final_top5_1 - final_top5_2
)

best_to_final_difference = abs(
    float(saved_checkpoint["best_accuracy"]) - final_top1_1
)

print(
    f"Repeated Top-1 difference: "
    f"{repeat_top1_difference:.6f} pp"
)

print(
    f"Repeated Top-5 difference: "
    f"{repeat_top5_difference:.6f} pp"
)

print(
    f"Best-validation vs final Top-1 difference: "
    f"{best_to_final_difference:.6f} pp"
)

if (
    repeat_top1_difference > 1e-6
    or repeat_top5_difference > 1e-6
):

    print(
        "WARNING: Repeated evaluation did not produce identical "
        "metrics. Investigate nondeterminism before interpreting results."
    )

else:
    print("Repeated evaluation is consistent.")

if best_to_final_difference > 1e-6:

    print(
        "WARNING: Best epoch validation accuracy and restored-checkpoint "
        "accuracy differ. Do not treat these values as interchangeable."
    )

else:
    print("Restored checkpoint reproduces its best validation Top-1.")


# ============================================================
# 17. SAVE RESULTS
# ============================================================

top1_drop = fp32_top1 - final_top1_1
top5_drop = fp32_top5 - final_top5_1

results = {
    "experiment": f"INT{BITS} QAT fake quantization",
    "architecture": CONFIG["architecture"],
    "dataset": CONFIG["dataset"],
    "fp32_checkpoint_epoch": fp32_checkpoint.get("epoch"),
    "fp32_checkpoint_sha256": sha256_file(FP32_CHECKPOINT),
    "best_epoch": best_epoch,
    "best_validation_top1": float(
        saved_checkpoint["best_accuracy"]
    ),
    "fp32_loss": fp32_loss,
    "fp32_top1": fp32_top1,
    "fp32_top5": fp32_top5,
    "int_qat_loss": final_loss_1,
    "int_qat_top1": final_top1_1,
    "int_qat_top5": final_top5_1,
    "top1_degradation_percentage_points": top1_drop,
    "top5_degradation_percentage_points": top5_drop,
    "repeat_top1_difference_percentage_points": (
        repeat_top1_difference
    ),
    "repeat_top5_difference_percentage_points": (
        repeat_top5_difference
    ),
    "best_to_final_top1_difference_percentage_points": (
        best_to_final_difference
    ),
    "total_training_time_hours": (
        total_training_time / 3600
    ),
    "weight_bits": BITS,
    "weight_range": [
        WEIGHT_QMIN,
        WEIGHT_QMAX,
    ],
    "activation_bits": BITS,
    "activation_range": [
        ACTIVATION_QMIN,
        ACTIVATION_QMAX,
    ],
    "weight_qscheme": "per_channel_symmetric",
    "activation_qscheme": "per_tensor_affine",
    "execution_type": (
        "FP32 operators with low-bit fake quantization"
    ),
    "native_low_bit_execution": False,
    "repeated_evaluation_consistent": (
        repeat_top1_difference <= 1e-6
        and repeat_top5_difference <= 1e-6
    ),
    "best_checkpoint_reproduced": (
        best_to_final_difference <= 1e-6
    ),
}

results_json = (
    RESULT_DIR / f"int{BITS}_qat_results.json"
)

results_csv = (
    RESULT_DIR / f"int{BITS}_qat_results.csv"
)

with open(results_json, "w") as f:
    json.dump(results, f, indent=4)

with open(results_csv, "w", newline="") as f:

    writer = csv.DictWriter(
        f,
        fieldnames=results.keys(),
    )

    writer.writeheader()
    writer.writerow(results)

# Save a state-dict-only artifact with metadata.
torch.save(
    {
        "model_state_dict": saved_checkpoint["model_state_dict"],
        "best_epoch": best_epoch,
        "best_accuracy": saved_checkpoint["best_accuracy"],
        "config": CONFIG,
        "fp32_checkpoint_sha256": sha256_file(
            FP32_CHECKPOINT
        ),
    },
    CHECKPOINT_DIR / f"best_int{BITS}_qat_state_dict.pth",
)


# ============================================================
# 18. FINAL SUMMARY
# ============================================================

print("\n" + "=" * 76)
print(f"INT{BITS} QAT EXPERIMENT COMPLETED")
print("=" * 76)

print("Best epoch:", best_epoch)

print(f"FP32 Top-1: {fp32_top1:.2f}%")
print(f"INT{BITS} QAT Top-1: {final_top1_1:.2f}%")

print(f"FP32 Top-5: {fp32_top5:.2f}%")
print(f"INT{BITS} QAT Top-5: {final_top5_1:.2f}%")

print(
    f"Top-1 degradation: "
    f"{top1_drop:.2f} percentage points"
)

print(
    f"Top-5 degradation: "
    f"{top5_drop:.2f} percentage points"
)

print(
    f"Training time: "
    f"{total_training_time / 3600:.2f} hours"
)

print("\nSaved files:")
print(best_checkpoint_path)
print(latest_checkpoint_path)
print(
    CHECKPOINT_DIR /
    f"best_int{BITS}_qat_state_dict.pth"
)
print(LOG_DIR / "training_history.csv")
print(EXPERIMENT_DIR / f"int{BITS}_qat_config.json")
print(results_json)
print(results_csv)

print("\nIMPORTANT:")
print(f"This is INT{BITS} fake-quantization QAT.")
print("It uses FP32 operators with restricted quantization ranges.")
print("Native packed low-bit inference and hardware speedup are NOT measured.")
