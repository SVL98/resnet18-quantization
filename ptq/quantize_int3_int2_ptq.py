
import os
import random
import time
import copy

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

    "output_dir": "results/individual",

    "backend": "x86",

    "quantization_configs": {
        "INT3": {
            "weight_quant_min": -3,
            "weight_quant_max": 3,
            "activation_quant_min": 0,
            "activation_quant_max": 7
        },

        "INT2": {
            "weight_quant_min": -1,
            "weight_quant_max": 1,
            "activation_quant_min": 0,
            "activation_quant_max": 3
        }
    }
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
# DEVICE AND OUTPUT DIRECTORIES
# ============================================================

set_seed(CONFIG["seed"])

torch.backends.quantized.engine = CONFIG["backend"]

DEVICE = torch.device("cpu")

INT3_OUTPUT_DIR = os.path.join(
    CONFIG["output_dir"], "int3"
)

INT2_OUTPUT_DIR = os.path.join(
    CONFIG["output_dir"], "int2"
)

os.makedirs(INT3_OUTPUT_DIR, exist_ok=True)
os.makedirs(INT2_OUTPUT_DIR, exist_ok=True)

print("=" * 70)
print("SMALL-STEM RESNET-18: INT3 AND INT2 PTQ")
print("=" * 70)

print("PyTorch version:", torch.__version__)
print("Quantization backend:", torch.backends.quantized.engine)
print("Inference device:", DEVICE)
print("Calibration images:", CONFIG["calibration_images"])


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

    rng = random.Random(CONFIG["seed"])

    class_indices = {
        i: [] for i in range(CONFIG["num_classes"])
    }

    for index, (_, label) in enumerate(train_dataset.samples):
        class_indices[label].append(index)

    calibration_indices = []

    for class_id in range(CONFIG["num_classes"]):

        selected = rng.sample(
            class_indices[class_id],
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

            predicted = outputs.topk(1, dim=1)[1]

            correct_top1 += (
                predicted.squeeze(1) == labels
            ).sum().item()

            predicted_top5 = outputs.topk(5, dim=1)[1]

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

    print(f"Loss           : {avg_loss:.4f}")
    print(f"Top-1 Accuracy : {top1_accuracy:.2f}%")
    print(f"Top-5 Accuracy : {top5_accuracy:.2f}%")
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

def prepare_quantization(model, quant_config, precision):

    print(f"\nPreparing FX {precision} PTQ...")

    model.eval()

    # Activation observer
    activation_observer = MinMaxObserver.with_args(

        dtype=torch.quint8,

        qscheme=torch.per_tensor_affine,

        quant_min=quant_config["activation_quant_min"],
        quant_max=quant_config["activation_quant_max"],

        reduce_range=False
    )

    # Weight observer
    weight_observer = PerChannelMinMaxObserver.with_args(

        dtype=torch.qint8,

        qscheme=torch.per_channel_symmetric,

        quant_min=quant_config["weight_quant_min"],
        quant_max=quant_config["weight_quant_max"],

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

    print(f"{precision} FX graph preparation completed.")

    return prepared_model


# ============================================================
# CALIBRATION
# ============================================================

def calibrate_model(
    prepared_model,
    calibration_loader,
    precision
):

    print(f"\nStarting {precision} PTQ calibration...")

    print(
        "Calibration images:",
        len(calibration_loader.dataset)
    )

    prepared_model.eval()

    start_time = time.time()

    with torch.inference_mode():

        for batch_idx, (images, _) in enumerate(calibration_loader):

            images = images.to(DEVICE)

            prepared_model(images)

            if (batch_idx + 1) % 2 == 0:

                print(
                    f"{precision} calibration batches: "
                    f"{batch_idx + 1}/{len(calibration_loader)}"
                )

    elapsed_time = time.time() - start_time

    print(f"\n{precision} calibration completed.")

    print(
        f"Calibration time: {elapsed_time:.2f} seconds"
    )

    return prepared_model


# ============================================================
# CONVERSION
# ============================================================

def convert_model(prepared_model, output_dir, precision):

    print(f"\nConverting model to {precision} range...")

    start_time = time.time()

    prepared_model.eval()

    quantized_model = convert_fx(prepared_model)

    quantized_model.eval()

    elapsed_time = time.time() - start_time

    print(f"{precision} conversion completed.")

    print(
        f"Conversion time: {elapsed_time:.2f} seconds"
    )

    model_path = os.path.join(
        output_dir,
        f"small_stem_resnet18_{precision.lower()}_fx_state.pth"
    )

    torch.save(
        quantized_model.state_dict(),
        model_path
    )

    print("\nQuantized model saved:")
    print(model_path)

    return quantized_model


# ============================================================
# RUN ONE QUANTIZATION EXPERIMENT
# ============================================================

def run_quantization_experiment(
    precision,
    quant_config,
    fp32_model,
    calibration_loader,
    validation_loader
):

    print("\n" + "#" * 70)
    print(f"STARTING {precision} PTQ EXPERIMENT")
    print("#" * 70)

    if precision == "INT3":
        output_dir = INT3_OUTPUT_DIR

    elif precision == "INT2":
        output_dir = INT2_OUTPUT_DIR

    else:
        raise ValueError(f"Unsupported precision: {precision}")

    # Independent copy of FP32 model
    model = copy.deepcopy(fp32_model)

    # 1. Prepare FX graph
    prepared_model = prepare_quantization(
        model,
        quant_config,
        precision
    )

    # 2. Calibration
    prepared_model = calibrate_model(
        prepared_model,
        calibration_loader,
        precision
    )

    # 3. Conversion
    quantized_model = convert_model(
        prepared_model,
        output_dir,
        precision
    )

    # 4. Evaluation
    quantized_results = evaluate_model(
        quantized_model,
        validation_loader,
        description=f"{precision} PTQ EVALUATION"
    )

    # 5. Accuracy degradation
    return quantized_results


# ============================================================
# MAIN EXPERIMENT
# ============================================================

def main():

    # 1. Load datasets
    calibration_loader, validation_loader = (
        get_calibration_and_validation_loaders()
    )

    # 2. Load FP32 model
    fp32_model = load_fp32_model()

    # 3. Evaluate FP32 baseline
    fp32_results = evaluate_model(
        fp32_model,
        validation_loader,
        description="FP32 BASELINE EVALUATION"
    )

    all_results = {
        "FP32": {
            **fp32_results,
            "top1_accuracy_drop": 0.0,
            "top5_accuracy_drop": 0.0
        }
    }

    # 4. Run INT3 and INT2 sequentially
    for precision, quant_config in (
        CONFIG["quantization_configs"].items()
    ):

        quantized_results = run_quantization_experiment(
            precision=precision,
            quant_config=quant_config,
            fp32_model=fp32_model,
            calibration_loader=calibration_loader,
            validation_loader=validation_loader
        )

        accuracy_drop = (
            fp32_results["top1_accuracy"]
            - quantized_results["top1_accuracy"]
        )

        top5_accuracy_drop = (
            fp32_results["top5_accuracy"]
            - quantized_results["top5_accuracy"]
        )

        all_results[precision] = {
            **quantized_results,
            "top1_accuracy_drop": accuracy_drop,
            "top5_accuracy_drop": top5_accuracy_drop
        }

        # Save individual experiment results
        output_dir = (
            INT3_OUTPUT_DIR if precision == "INT3"
            else INT2_OUTPUT_DIR
        )

        results_path = os.path.join(
            output_dir,
            f"{precision.lower()}_ptq_results.csv"
        )

        pd.DataFrame([
            all_results[precision]
        ]).to_csv(
            results_path,
            index=False
        )

        print(f"\n{precision} results saved:")
        print(results_path)

    # ========================================================
    # COMBINED RESULTS
    # ========================================================

    comparison_rows = []

    for precision, result in all_results.items():

        comparison_rows.append({

            "Precision": precision,

            "Loss": result["loss"],

            "Top1_Accuracy": result["top1_accuracy"],

            "Top5_Accuracy": result["top5_accuracy"],

            "Evaluation_Time": result["evaluation_time"],

            "Top1_Accuracy_Drop": result["top1_accuracy_drop"],

            "Top5_Accuracy_Drop": result["top5_accuracy_drop"]
        })

    comparison_df = pd.DataFrame(comparison_rows)

    comparison_dir = os.path.join(
        CONFIG["output_dir"],
        "comparisons"
    )

    os.makedirs(comparison_dir, exist_ok=True)

    comparison_path = os.path.join(
        comparison_dir,
        "int3_int2_ptq_comparison.csv"
    )

    comparison_df.to_csv(
        comparison_path,
        index=False
    )

    # ========================================================
    # FINAL SUMMARY
    # ========================================================

    print("\n" + "=" * 70)
    print("INT3 AND INT2 PTQ EXPERIMENTS COMPLETED")
    print("=" * 70)

    print(
        f"{'Precision':<12}"
        f"{'Top-1':<12}"
        f"{'Top-5':<12}"
        f"{'Top-1 Drop':<15}"
    )

    print("-" * 55)

    for precision, result in all_results.items():

        print(
            f"{precision:<12}"
            f"{result['top1_accuracy']:<12.2f}"
            f"{result['top5_accuracy']:<12.2f}"
            f"{result['top1_accuracy_drop']:<15.2f}"
        )

    print("\nCombined comparison saved:")
    print(comparison_path)


if __name__ == "__main__":

    main()
