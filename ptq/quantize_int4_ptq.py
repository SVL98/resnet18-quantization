import os
import random
import time

import numpy as np
import pandas as pd

import torch
import torch.nn as nn

from torch.utils.data import DataLoader, Subset
from torchvision import transforms

from torch.ao.quantization import (
    QConfig,
    QConfigMapping,
    MinMaxObserver,
    PerChannelMinMaxObserver
)

from torch.ao.quantization.quantize_fx import (
    prepare_fx,
    convert_fx
)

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
        "checkpoints/baseline/"
        "small_stem_resnet18_150/best_resnet18.pth"
    ),

    "output_dir": "results/individual/int4",

    "backend": "x86",

    "weight_bits": 4,
    "activation_bits": 4,

    "weight_quant_min": -7,
    "weight_quant_max": 7,

    "activation_quant_min": 0,
    "activation_quant_max": 15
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
print("SMALL-STEM RESNET-18: INT4 PTQ DIAGNOSTIC")
print("=" * 65)

print("PyTorch version:", torch.__version__)
print("Quantization backend:", torch.backends.quantized.engine)
print("Inference device:", DEVICE)
print("Calibration images:", CONFIG["calibration_images"])

print("Weight precision target: INT4")
print("Activation precision target: INT4")

print(
    "Weight range:",
    CONFIG["weight_quant_min"],
    "to",
    CONFIG["weight_quant_max"]
)

print(
    "Activation range:",
    CONFIG["activation_quant_min"],
    "to",
    CONFIG["activation_quant_max"]
)


# ============================================================
# DATASET AND CALIBRATION LOADER
# ============================================================

def get_calibration_and_validation_loaders():

    eval_transform = transforms.Compose([

        transforms.ToTensor(),

        transforms.Normalize(
            mean=(0.4802, 0.4481, 0.3975),
            std=(0.2302, 0.2265, 0.2262)
        )
    ])

    train_dataset = TinyImageNetDataset(
        root=CONFIG["dataset_path"],
        split="train",
        transform=eval_transform
    )

    # Select exactly 5 images per class
    rng = random.Random(CONFIG["seed"])

    class_indices = {
        i: [] for i in range(CONFIG["num_classes"])
    }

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

    assert len(calibration_indices) == (
        CONFIG["calibration_images"]
    )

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

    # Complete validation dataset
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
    print(
        "Images per class:",
        CONFIG["calibration_images_per_class"]
    )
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

    model.load_state_dict(
        checkpoint["model_state_dict"]
    )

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

    top1_accuracy = (
        100.0 * correct_top1 / total_samples
    )

    top5_accuracy = (
        100.0 * correct_top5 / total_samples
    )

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

    print("\nPreparing model for FX INT4-range PTQ...")

    model.eval()

    # --------------------------------------------------------
    # ACTIVATION OBSERVER
    # --------------------------------------------------------
    # Unsigned 4-bit target range: 0 to 15
    # Per-tensor affine quantization
    # --------------------------------------------------------

    activation_observer = MinMaxObserver.with_args(

        dtype=torch.quint8,

        qscheme=torch.per_tensor_affine,

        quant_min=CONFIG["activation_quant_min"],
        quant_max=CONFIG["activation_quant_max"],

        reduce_range=False
    )

    # --------------------------------------------------------
    # WEIGHT OBSERVER
    # --------------------------------------------------------
    # Signed 4-bit target range: -7 to +7
    # Per-output-channel symmetric quantization
    # --------------------------------------------------------

    weight_observer = PerChannelMinMaxObserver.with_args(

        dtype=torch.qint8,

        qscheme=torch.per_channel_symmetric,

        quant_min=CONFIG["weight_quant_min"],
        quant_max=CONFIG["weight_quant_max"],

        ch_axis=0,

        reduce_range=False
    )

    qconfig = QConfig(

        activation=activation_observer,

        weight=weight_observer
    )

    qconfig_mapping = QConfigMapping().set_global(qconfig)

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

    print("\nStarting INT4 PTQ calibration...")

    print(
        "Calibration images:",
        len(calibration_loader.dataset)
    )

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

    print(
        f"Calibration time: {elapsed_time:.2f} seconds"
    )

    return prepared_model


# ============================================================
# CONVERTED MODEL DIAGNOSTICS
# ============================================================

def inspect_converted_model(quantized_model):

    report_path = os.path.join(
        CONFIG["output_dir"],
        "int4_fx_diagnostic_report.txt"
    )

    report = []

    def log(message=""):

        print(message)
        report.append(str(message))

    log("\n" + "=" * 75)
    log("CONVERTED FX MODEL DIAGNOSTICS")
    log("=" * 75)

    # --------------------------------------------------------
    # 1. BACKEND
    # --------------------------------------------------------

    log("\n[1] QUANTIZATION BACKEND")

    log(
        f"Quantized engine: "
        f"{torch.backends.quantized.engine}"
    )

    # --------------------------------------------------------
    # 2. CONVERTED FX GRAPH
    # --------------------------------------------------------

    log("\n[2] CONVERTED FX GRAPH")

    log(str(quantized_model.graph))

    # --------------------------------------------------------
    # 3. CONVERTED MODULE TYPES
    # --------------------------------------------------------

    log("\n[3] CONVERTED MODULE TYPES AND WEIGHT DETAILS")

    quantized_module_count = 0

    for name, module in quantized_model.named_modules():

        module_type = type(module)

        module_text = (
            f"{module_type.__module__}."
            f"{module_type.__name__}"
        )

        if "quantized" in module_text.lower():

            quantized_module_count += 1

            log(f"\nModule: {name or '<root>'}")
            log(f"Type: {module_text}")

            if hasattr(module, "weight"):

                try:

                    weight = module.weight()

                    log(f"Weight dtype: {weight.dtype}")
                    log(f"Weight shape: {tuple(weight.shape)}")

                    log(
                        f"Is quantized tensor: "
                        f"{weight.is_quantized}"
                    )

                    if weight.is_quantized:

                        log(
                            f"Weight qscheme: "
                            f"{weight.qscheme()}"
                        )

                        integer_weight = weight.int_repr()

                        log(
                            "Stored integer range: "
                            f"{integer_weight.min().item()} to "
                            f"{integer_weight.max().item()}"
                        )

                        if weight.qscheme() in (
                            torch.per_channel_affine,
                            torch.per_channel_symmetric
                        ):

                            log(
                                "Per-channel scales: "
                                f"{weight.q_per_channel_scales()}"
                            )

                            log(
                                "Per-channel zero-points: "
                                f"{weight.q_per_channel_zero_points()}"
                            )

                            log(
                                "Channel axis: "
                                f"{weight.q_per_channel_axis()}"
                            )

                        else:

                            log(
                                f"Scale: {weight.q_scale()}"
                            )

                            log(
                                f"Zero-point: {weight.q_zero_point()}"
                            )

                    else:

                        log(
                            "Weight is not a quantized tensor."
                        )

                except Exception as exc:

                    log(
                        f"Weight inspection unavailable: {exc}"
                    )

    log(
        f"\nTotal quantized modules found: "
        f"{quantized_module_count}"
    )

    # --------------------------------------------------------
    # 4. QUANTIZE / DEQUANTIZE GRAPH NODES
    # --------------------------------------------------------

    log("\n[4] QUANTIZATION-RELATED GRAPH NODES")

    found = False

    for node in quantized_model.graph.nodes:

        target = str(node.target)

        if any(
            key in target.lower()
            for key in (
                "quantize",
                "dequantize",
                "conv",
                "linear",
                "add",
                "relu"
            )
        ):

            found = True

            log(
                f"{node.op}: {node.name} | "
                f"target={target} | "
                f"args={node.args}"
            )

    if not found:

        log("No matching nodes found.")

    # --------------------------------------------------------
    # 5. INTERPRETATION
    # --------------------------------------------------------

    log("\n[5] IMPORTANT INTERPRETATION")

    log(
        "This experiment configures restricted 4-bit "
        "quantization ranges."
    )

    log(
        "However, torch.qint8 and torch.quint8 are "
        "8-bit storage dtypes."
    )

    log(
        "The x86 quantization backend is an INT8 backend. "
        "This diagnostic does not establish native packed "
        "INT4 storage or native INT4 kernel execution."
    )

    # --------------------------------------------------------
    # SAVE REPORT
    # --------------------------------------------------------

    with open(
        report_path,
        "w",
        encoding="utf-8"
    ) as file:

        file.write("\n".join(report))

    print("\nDiagnostic report saved:")
    print(report_path)


# ============================================================
# INT4-RANGE CONVERSION
# ============================================================

def convert_to_int4(prepared_model):

    print(
        "\nConverting calibrated model "
        "to INT4-range PTQ..."
    )

    start_time = time.time()

    prepared_model.eval()

    quantized_model = convert_fx(prepared_model)

    quantized_model.eval()

    elapsed_time = time.time() - start_time

    print("FX conversion completed.")

    print(
        f"Conversion time: {elapsed_time:.2f} seconds"
    )

    # NEW: Inspect the actual converted model
    inspect_converted_model(quantized_model)

    # Save under a new filename
    model_path = os.path.join(
        CONFIG["output_dir"],
        "small_stem_resnet18_int4_fx_diagnostic_state.pth"
    )

    torch.save(
        quantized_model.state_dict(),
        model_path
    )

    print("\nDiagnostic model state saved:")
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

    # 2. Load trained FP32 model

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

    # 6. Convert FP32 model

    int4_model = convert_to_int4(prepared_model)

    # 7. Evaluate converted model

    int4_results = evaluate_model(
        int4_model,
        validation_loader,
        description="INT4-RANGE PTQ EVALUATION"
    )

    # 8. Calculate accuracy degradation

    accuracy_drop = (
        fp32_results["top1_accuracy"]
        - int4_results["top1_accuracy"]
    )

    top5_accuracy_drop = (
        fp32_results["top5_accuracy"]
        - int4_results["top5_accuracy"]
    )

    # 9. Save experimental results

    results = {

        "FP32": fp32_results,

        "INT4_PTQ": int4_results,

        "Top1_accuracy_drop": accuracy_drop,

        "Top5_accuracy_drop": top5_accuracy_drop
    }

    results_path = os.path.join(
        CONFIG["output_dir"],
        "int4_ptq_diagnostic_results.csv"
    )

    pd.DataFrame(results).to_csv(
        results_path,
        index=True
    )

    # --------------------------------------------------------
    # FINAL SUMMARY
    # --------------------------------------------------------

    print("\n" + "=" * 65)
    print("INT4 PTQ DIAGNOSTIC EXPERIMENT COMPLETED")
    print("=" * 65)

    print(
        f"FP32 Top-1       : "
        f"{fp32_results['top1_accuracy']:.2f}%"
    )

    print(
        f"INT4-range Top-1 : "
        f"{int4_results['top1_accuracy']:.2f}%"
    )

    print(
        f"Top-1 accuracy drop: "
        f"{accuracy_drop:.2f} percentage points"
    )

    print(
        f"FP32 Top-5       : "
        f"{fp32_results['top5_accuracy']:.2f}%"
    )

    print(
        f"INT4-range Top-5 : "
        f"{int4_results['top5_accuracy']:.2f}%"
    )

    print(
        f"Top-5 accuracy drop: "
        f"{top5_accuracy_drop:.2f} percentage points"
    )

    print("\nResults saved:", results_path)


if __name__ == "__main__":

    main()