import os
import copy
import random
import time

import numpy as np
import pandas as pd

import torch
import torch.nn as nn

from torch.utils.data import DataLoader, Subset
from torchvision import transforms

from torch.ao.quantization import get_default_qconfig_mapping
from torch.ao.quantization.quantize_fx import prepare_fx, convert_fx

from model_small_stem import ResNet18SmallStem
from dataset import TinyImageNetDataset


# ============================================================
# CONFIGURATION
# ============================================================

CONFIG = {
    "seed": 42,
    "num_classes": 200,
    "batch_size": 128,
    "num_workers": 4,
    "calibration_images": 1000,
    "calibration_images_per_class": 5,
    "dataset_path": "./data/tiny-imagenet-200",
    "checkpoint_path": (
        "checkpoints/small_stem_resnet18/best_resnet18.pth"
    ),
    "output_dir": "quantization_results/small_stem_ptq",
    "backend": "x86",
}


# ============================================================
# REPRODUCIBILITY
# ============================================================

def set_seed(seed):

    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)

    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


# ============================================================
# DEVICE AND OUTPUT DIRECTORY
# ============================================================

set_seed(CONFIG["seed"])

torch.backends.quantized.engine = CONFIG["backend"]

DEVICE = torch.device("cpu")

os.makedirs(CONFIG["output_dir"], exist_ok=True)

print("=" * 65)
print("SMALL-STEM RESNET-18: INT8 POST-TRAINING QUANTIZATION")
print("=" * 65)

print("PyTorch version:", torch.__version__)
print("Quantization backend:", torch.backends.quantized.engine)
print("Inference device:", DEVICE)
print("Calibration images:", CONFIG["calibration_images"])

# ============================================================
# DATASET AND CALIBRATION LOADER
# ============================================================

def get_calibration_and_validation_loaders():

    # Same deterministic preprocessing used during validation
    eval_transform = transforms.Compose([
        transforms.ToTensor(),
        transforms.Normalize(
            mean=(0.4802, 0.4481, 0.3975),
            std=(0.2302, 0.2265, 0.2262)
        )
    ])

    # Load training dataset without random augmentation
    train_dataset = TinyImageNetDataset(
        root=CONFIG["dataset_path"],
        split="train",
        transform=eval_transform
    )

    # Select exactly 5 images per class
    rng = random.Random(CONFIG["seed"])

    class_indices = {i: [] for i in range(CONFIG["num_classes"])}

    for index, (_, label) in enumerate(train_dataset.samples):
        class_indices[label].append(index)

    calibration_indices = []

    for class_id in range(CONFIG["num_classes"]):

        indices = class_indices[class_id]

        selected = rng.sample(
            indices,
            CONFIG["calibration_images_per_class"]
        )

        calibration_indices.extend(selected)

    assert len(calibration_indices) == CONFIG["calibration_images"]

    calibration_dataset = Subset(
        train_dataset,
        calibration_indices
    )

    calibration_loader = DataLoader(
        calibration_dataset,
        batch_size=CONFIG["batch_size"],
        shuffle=False,
        num_workers=CONFIG["num_workers"],
        pin_memory=False
    )

    # Load the complete validation dataset separately
    val_dataset = TinyImageNetDataset(
        root=CONFIG["dataset_path"],
        split="val",
        transform=eval_transform
    )

    validation_loader = DataLoader(
        val_dataset,
        batch_size=CONFIG["batch_size"],
        shuffle=False,
        num_workers=CONFIG["num_workers"],
        pin_memory=False
    )

    print("\nDataset verification")
    print("-" * 50)
    print("Calibration images:", len(calibration_dataset))
    print("Calibration classes:", len(class_indices))
    print("Images per class:", CONFIG["calibration_images_per_class"])
    print("Validation images:", len(val_dataset))

    return calibration_loader, validation_loader



# ============================================================
# LOAD FP32 CHECKPOINT
# ============================================================

def load_fp32_model():

    print("\nLoading FP32 checkpoint...")

    model = ResNet18SmallStem(
        num_classes=CONFIG["num_classes"]
    )

    checkpoint = torch.load(
        CONFIG["checkpoint_path"],
        map_location="cpu",
        weights_only=False
    )

    model.load_state_dict(checkpoint["model_state_dict"])

    model.to(DEVICE)
    model.eval()

    print("Checkpoint loaded successfully.")
    print("Checkpoint epoch:", checkpoint["epoch"])
    print("Checkpoint accuracy:", checkpoint["best_accuracy"])

    return model


# ============================================================
# MODEL EVALUATION
# ============================================================

def evaluate_model(model, data_loader, description="Evaluation"):

    model.eval()

    criterion = nn.CrossEntropyLoss()

    total_loss = 0.0
    correct_top1 = 0
    correct_top5 = 0
    total_samples = 0

    start_time = time.time()

    with torch.inference_mode():

        for images, labels in data_loader:

            images = images.to(DEVICE)
            labels = labels.to(DEVICE)

            outputs = model(images)

            loss = criterion(outputs, labels)

            total_loss += loss.item() * images.size(0)

            # Top-1 accuracy
            _, predicted = outputs.topk(1, dim=1)

            correct_top1 += (
                predicted.squeeze(1) == labels
            ).sum().item()

            # Top-5 accuracy
            _, predicted_top5 = outputs.topk(5, dim=1)

            correct_top5 += (
                predicted_top5 == labels.unsqueeze(1)
            ).any(dim=1).sum().item()

            total_samples += labels.size(0)

    elapsed_time = time.time() - start_time

    avg_loss = total_loss / total_samples

    top1_accuracy = 100.0 * correct_top1 / total_samples
    top5_accuracy = 100.0 * correct_top5 / total_samples

    print("\n" + "=" * 60)
    print(description)
    print("=" * 60)

    print(f"Loss          : {avg_loss:.4f}")
    print(f"Top-1 Accuracy: {top1_accuracy:.2f}%")
    print(f"Top-5 Accuracy: {top5_accuracy:.2f}%")
    print(f"Evaluation Time: {elapsed_time:.2f} seconds")

    return {
        "loss": avg_loss,
        "top1_accuracy": top1_accuracy,
        "top5_accuracy": top5_accuracy,
        "evaluation_time": elapsed_time
    }


# ============================================================
# FX GRAPH PREPARATION
# ============================================================

def prepare_quantization(model):

    print("\nPreparing model for FX Static Quantization...")

    model.eval()

    # Default x86 INT8 quantization configuration
    qconfig_mapping = get_default_qconfig_mapping(
        CONFIG["backend"]
    )

    # Example input required for FX graph tracing
    example_inputs = (
        torch.randn(1, 3, 64, 64),
    )

    prepared_model = prepare_fx(
        model,
        qconfig_mapping,
        example_inputs
    )

    print("FX graph preparation completed.")

    return prepared_model


# ============================================================
# CALIBRATION
# ============================================================

def calibrate_model(prepared_model, calibration_loader):

    print("\nStarting PTQ calibration...")
    print("Calibration images:", len(calibration_loader.dataset))

    prepared_model.eval()

    start_time = time.time()

    with torch.inference_mode():

        for batch_idx, (images, _) in enumerate(calibration_loader):

            images = images.to(DEVICE)

            # Forward pass updates activation observers
            prepared_model(images)

            if (batch_idx + 1) % 2 == 0:
                print(
                    f"Calibration batches: "
                    f"{batch_idx + 1}/{len(calibration_loader)}"
                )

    elapsed_time = time.time() - start_time

    print("\nCalibration completed.")
    print(f"Calibration time: {elapsed_time:.2f} seconds")

    return prepared_model

# ============================================================
# INT8 CONVERSION
# ============================================================

def convert_to_int8(prepared_model):

    print("\nConverting calibrated model to INT8...")

    start_time = time.time()

    prepared_model.eval()

    quantized_model = convert_fx(prepared_model)

    quantized_model.eval()

    elapsed_time = time.time() - start_time

    print("INT8 conversion completed.")
    print(f"Conversion time: {elapsed_time:.2f} seconds")

    print("\nConverted model architecture:")
    print(quantized_model)

    # Save the converted model
    model_path = os.path.join(
        CONFIG["output_dir"],
        "small_stem_resnet18_int8_state.pth"
    )

    torch.save(  quantized_model.state_dict(),
    model_path)

    print("\nQuantized model saved:")
    print(model_path)

    return quantized_model

# ============================================================
# MAIN EXPERIMENT
# ============================================================

def main():

    # 1. Load calibration and validation datasets
    calibration_loader, validation_loader = (
        get_calibration_and_validation_loaders()
    )

    # 2. Load the trained FP32 model
    fp32_model = load_fp32_model()

    # 3. Evaluate FP32 reference
    fp32_results = evaluate_model(
        fp32_model,
        validation_loader,
        description="FP32 BASELINE EVALUATION"
    )

    # 4. Prepare FX quantization graph
    prepared_model = prepare_quantization(fp32_model)

    # 5. Calibrate activation observers
    prepared_model = calibrate_model(
        prepared_model,
        calibration_loader
    )

    # 6. Convert FP32 model into INT8
    int8_model = convert_to_int8(prepared_model)

    # 7. Evaluate INT8 model
    int8_results = evaluate_model(
        int8_model,
        validation_loader,
        description="INT8 PTQ EVALUATION"
    )

    # 8. Calculate accuracy degradation
    accuracy_drop = (
        fp32_results["top1_accuracy"]
        - int8_results["top1_accuracy"]
    )

    # 9. Save experimental results
    results = {
        "FP32": fp32_results,
        "INT8_PTQ": int8_results,
        "Top1_accuracy_drop": accuracy_drop
    }

    results_path = os.path.join(
        CONFIG["output_dir"],
        "ptq_results.csv"
    )

    pd.DataFrame(results).to_csv(
        results_path,
        index=True
    )

    print("\n" + "=" * 65)
    print("PTQ EXPERIMENT COMPLETED")
    print("=" * 65)

    print(f"FP32 Top-1       : {fp32_results['top1_accuracy']:.2f}%")
    print(f"INT8 Top-1       : {int8_results['top1_accuracy']:.2f}%")
    print(f"Accuracy drop    : {accuracy_drop:.2f} percentage points")

    print("\nResults saved:", results_path)


if __name__ == "__main__":
    main()