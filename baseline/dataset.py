
import os
from pathlib import Path

from PIL import Image
from torch.utils.data import Dataset, DataLoader
from torchvision import transforms


class TinyImageNetDataset(Dataset):

    def __init__(self, root, split="train", transform=None):

        self.root = Path(root)
        self.split = split
        self.transform = transform

        # Read the 200 class IDs in the official order
        wnids_path = self.root / "wnids.txt"

        with open(wnids_path, "r") as f:
            self.classes = [line.strip() for line in f if line.strip()]

        self.class_to_idx = {
            class_id: idx
            for idx, class_id in enumerate(self.classes)
        }

        self.samples = []

        # ---------------- Training Dataset ----------------
        if split == "train":

            train_dir = self.root / "train"

            for class_id in self.classes:

                image_dir = train_dir / class_id / "images"

                for image_path in sorted(image_dir.glob("*.JPEG")):

                    self.samples.append(
                        (image_path, self.class_to_idx[class_id])
                    )

        # ---------------- Validation Dataset ----------------
        elif split == "val":

            val_dir = self.root / "val"
            image_dir = val_dir / "images"
            annotation_file = val_dir / "val_annotations.txt"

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

                    self.samples.append((image_path, label))

        else:
            raise ValueError(
                "split must be either 'train' or 'val'"
            )

        print(f"{split} dataset loaded: {len(self.samples)} images")

    def __len__(self):
        return len(self.samples)

    def __getitem__(self, index):

        image_path, label = self.samples[index]

        # Load the original image and ensure RGB format
        image = Image.open(image_path).convert("RGB")

        # Apply transformations
        if self.transform is not None:
            image = self.transform(image)

        return image, label


def get_dataloaders(
    root,
    batch_size=128,
    num_workers=4
):

    # Training transformations
    train_transform = transforms.Compose([

        transforms.RandomCrop(64, padding=4),

        transforms.RandomHorizontalFlip(),

        transforms.ToTensor(),

        transforms.Normalize(
            mean=(0.4802, 0.4481, 0.3975),
            std=(0.2302, 0.2265, 0.2262)
        )
    ])

    # Validation transformations
    val_transform = transforms.Compose([

        transforms.ToTensor(),

        transforms.Normalize(
            mean=(0.4802, 0.4481, 0.3975),
            std=(0.2302, 0.2265, 0.2262)
        )
    ])

    train_dataset = TinyImageNetDataset(
        root=root,
        split="train",
        transform=train_transform
    )

    val_dataset = TinyImageNetDataset(
        root=root,
        split="val",
        transform=val_transform
    )

    train_loader = DataLoader(
        train_dataset,
        batch_size=batch_size,
        shuffle=True,
        num_workers=num_workers,
        pin_memory=True,
        drop_last=False
    )

    val_loader = DataLoader(
        val_dataset,
        batch_size=batch_size,
        shuffle=False,
        num_workers=num_workers,
        pin_memory=True,
        drop_last=False
    )

    return train_loader, val_loader, train_dataset.classes
