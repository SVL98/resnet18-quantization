import torch
import torch.nn as nn

from pathlib import Path

from models.small_stem_resnet18 import ResNet18SmallStem

from torch.ao.quantization import (
    get_default_qat_qconfig,
    QConfigMapping
)

from torch.ao.quantization.quantize_fx import (
    prepare_qat_fx,
    convert_fx
)


PROJECT_DIR = Path(__file__).resolve().parent

FP32_CHECKPOINT = (
    PROJECT_DIR / "checkpoints/baseline/best_resnet18.pth"
)

INT8_STATE = (
    PROJECT_DIR / "checkpoints/qat/int8/int8_qat_state_dict.pth"
)

OUTPUT_MODEL = (
    PROJECT_DIR / "checkpoints/qat/int8/recovered_int8_state_dict.pth"
)


# Model architecture imported from models/small_stem_resnet18.py

# ------------------------------------------------------------
# 2. CHECK FILES AND BACKEND
# ------------------------------------------------------------

for path in [FP32_CHECKPOINT, INT8_STATE]:

    if not path.exists():
        raise FileNotFoundError(path)

torch.backends.quantized.engine = "x86"

print("PyTorch:", torch.__version__)
print("Quantized backend:", torch.backends.quantized.engine)


# ------------------------------------------------------------
# 3. LOAD ORIGINAL FP32 WEIGHTS
# ------------------------------------------------------------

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

model.cpu()
model.train()

print("\nOriginal FP32 weights loaded.")
print("Original checkpoint epoch:", checkpoint["epoch"])


# ------------------------------------------------------------
# 4. RECREATE THE ORIGINAL FX QAT GRAPH
# ------------------------------------------------------------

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

print("FX QAT graph reconstructed.")


# ------------------------------------------------------------
# 5. CONVERT TO INT8
# ------------------------------------------------------------

qat_model.eval()

int8_model = convert_fx(qat_model)

int8_model.eval()

print("FX graph converted to INT8.")


# ------------------------------------------------------------
# 6. LOAD SAVED INT8 STATE DICTIONARY
# ------------------------------------------------------------

int8_state = torch.load(
    INT8_STATE,
    map_location="cpu",
    weights_only=False
)

print("\nSaved state dictionary entries:", len(int8_state))

# Strict loading is intentional.
# Do not use strict=False to hide graph mismatches.

load_result = int8_model.load_state_dict(
    int8_state,
    strict=True
)

print("INT8 state dictionary loaded successfully.")
print(load_result)


# ------------------------------------------------------------
# 7. BASIC FORWARD-PASS VERIFICATION
# ------------------------------------------------------------

test_input = torch.randn(2, 3, 64, 64)

with torch.no_grad():
    output = int8_model(test_input)

print("\nForward-pass verification successful.")
print("Input shape:", tuple(test_input.shape))
print("Output shape:", tuple(output.shape))
print("Output dtype:", output.dtype)


# ------------------------------------------------------------
# 8. SAVE RECOVERED STATE DICTIONARY
# ------------------------------------------------------------

torch.save(
    int8_model.state_dict(),
    OUTPUT_MODEL
)

print("\nRecovered INT8 state dictionary saved:")
print(OUTPUT_MODEL)

print("\nRECOVERY COMPLETED.")

# ------------------------------------------------------------
# 9. TINY IMAGENET VALIDATION
# ------------------------------------------------------------

from torch.utils.data import Dataset, DataLoader
from torchvision import transforms
from PIL import Image

DATA_ROOT = PROJECT_DIR / "data" / "tiny-imagenet-200"


class TinyImageNetValidation(Dataset):

    def __init__(self, root):

        self.root = Path(root)

        with open(self.root / "wnids.txt") as f:
            self.classes = [x.strip() for x in f if x.strip()]

        self.class_to_idx = {
            name: i for i, name in enumerate(self.classes)
        }

        self.samples = []

        annotation_file = self.root / "val" / "val_annotations.txt"
        image_dir = self.root / "val" / "images"

        with open(annotation_file) as f:
            for line in f:
                parts = line.strip().split("\t")
                image_name, class_name = parts[0], parts[1]

                self.samples.append((
                    image_dir / image_name,
                    self.class_to_idx[class_name]
                ))

        self.transform = transforms.Compose([
            transforms.ToTensor(),
            transforms.Normalize(
                mean=(0.4802, 0.4481, 0.3975),
                std=(0.2302, 0.2265, 0.2262)
            )
        ])

    def __len__(self):
        return len(self.samples)

    def __getitem__(self, index):

        path, label = self.samples[index]
        image = Image.open(path).convert("RGB")

        return self.transform(image), label


val_dataset = TinyImageNetValidation(DATA_ROOT)

val_loader = DataLoader(
    val_dataset,
    batch_size=128,
    shuffle=False,
    num_workers=4,
    pin_memory=False
)

criterion = nn.CrossEntropyLoss()

int8_model.eval()

total_loss = 0.0
top1_correct = 0
top5_correct = 0
total = 0

with torch.inference_mode():

    for images, labels in val_loader:

        outputs = int8_model(images)

        loss = criterion(outputs, labels)

        batch_size = labels.size(0)

        total_loss += loss.item() * batch_size

        predictions = outputs.topk(5, dim=1).indices
        matches = predictions.eq(labels.view(-1, 1))

        top1_correct += matches[:, :1].sum().item()
        top5_correct += matches.sum().item()

        total += batch_size

print("\n" + "=" * 60)
print("RECOVERED INT8 VALIDATION RESULTS")
print("=" * 60)

print("Validation samples:", total)
print(f"INT8 Loss: {total_loss / total:.4f}")
print(f"INT8 Top-1: {100 * top1_correct / total:.2f}%")
print(f"INT8 Top-5: {100 * top5_correct / total:.2f}%")
