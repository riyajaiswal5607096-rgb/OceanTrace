import os
import cv2
import numpy as np
import torch
from torch.utils.data import Dataset, DataLoader
import segmentation_models_pytorch as smp


class OilSpillDataset(Dataset):

    def __init__(self, image_dir, mask_dir):

        self.image_dir = image_dir
        self.mask_dir = mask_dir

        self.images = sorted([
            f for f in os.listdir(image_dir)
            if f.lower().endswith(
                (".png", ".jpg", ".jpeg", ".tif", ".tiff")
            )
        ])

    def __len__(self):
        return len(self.images)

    def __getitem__(self, idx):

        image_name = self.images[idx]

        image_path = os.path.join(
            self.image_dir,
            image_name
        )

        mask_path = os.path.join(
            self.mask_dir,
            image_name
        )

        image = cv2.imread(
            image_path,
            cv2.IMREAD_GRAYSCALE
        )

        mask = cv2.imread(
            mask_path,
            cv2.IMREAD_GRAYSCALE
        )

        if image is None:
            raise ValueError(
                f"Could not read image: {image_path}"
            )

        if mask is None:
            raise ValueError(
                f"Could not read mask: {mask_path}"
            )

        image = cv2.resize(
            image,
            (256, 256)
        )

        mask = cv2.resize(
            mask,
            (256, 256)
        )

        image = (
            image.astype(np.float32) / 255.0
        )

        mask = (
            mask > 127
        ).astype(np.float32)

        image = np.expand_dims(
            image,
            axis=0
        )

        mask = np.expand_dims(
            mask,
            axis=0
        )

        return (
            torch.tensor(image),
            torch.tensor(mask)
        )


# ==============================
# PATHS
# ==============================

BASE_DIR = os.path.dirname(
    os.path.dirname(
        os.path.abspath(__file__)
    )
)

TRAIN_IMAGES = os.path.join(
    BASE_DIR,
    "dataset",
    "images",
    "train"
)

TRAIN_MASKS = os.path.join(
    BASE_DIR,
    "dataset",
    "masks",
    "train"
)

VAL_IMAGES = os.path.join(
    BASE_DIR,
    "dataset",
    "images",
    "val"
)

VAL_MASKS = os.path.join(
    BASE_DIR,
    "dataset",
    "masks",
    "val"
)


# ==============================
# DATASET
# ==============================

train_dataset = OilSpillDataset(
    TRAIN_IMAGES,
    TRAIN_MASKS
)

val_dataset = OilSpillDataset(
    VAL_IMAGES,
    VAL_MASKS
)


# Improved prototype size
train_dataset.images = (
    train_dataset.images[:1500]
)

val_dataset.images = (
    val_dataset.images[:300]
)


print(
    "Training images:",
    len(train_dataset)
)

print(
    "Validation images:",
    len(val_dataset)
)


# ==============================
# DATALOADERS
# ==============================

train_loader = DataLoader(
    train_dataset,
    batch_size=8,
    shuffle=True,
    num_workers=0
)

val_loader = DataLoader(
    val_dataset,
    batch_size=8,
    shuffle=False,
    num_workers=0
)


# ==============================
# MODEL
# ==============================

model = smp.Unet(
    encoder_name="resnet18",
    encoder_weights=None,
    in_channels=1,
    classes=1
)


# ==============================
# DEVICE
# ==============================

device = torch.device(
    "cuda"
    if torch.cuda.is_available()
    else "cpu"
)

print(
    "Device:",
    device
)

model = model.to(device)


# ==============================
# LOSS + OPTIMIZER
# ==============================

loss_fn = smp.losses.DiceLoss(
    mode="binary"
)

optimizer = torch.optim.Adam(
    model.parameters(),
    lr=0.001
)


# ==============================
# TRAINING
# ==============================

EPOCHS = 3

print()
print("Starting improved training...")
print()


for epoch in range(EPOCHS):

    model.train()

    total_loss = 0

    total_batches = len(
        train_loader
    )

    for batch_number, (
        images,
        masks
    ) in enumerate(
        train_loader,
        start=1
    ):

        images = images.to(device)

        masks = masks.to(device)

        optimizer.zero_grad()

        predictions = model(
            images
        )

        loss = loss_fn(
            predictions,
            masks
        )

        loss.backward()

        optimizer.step()

        total_loss += loss.item()


        if batch_number % 20 == 0:

            print(
                f"Epoch {epoch + 1}/{EPOCHS} "
                f"| Batch {batch_number}/{total_batches} "
                f"| Loss: {loss.item():.4f}"
            )


    average_loss = (
        total_loss / total_batches
    )

    print()

    print(
        f"Epoch [{epoch + 1}/{EPOCHS}] "
        f"Training Loss: {average_loss:.4f}"
    )

    print()


# ==============================
# SAVE MODEL
# ==============================

MODEL_PATH = os.path.join(
    BASE_DIR,
    "oil_spill_model.pth"
)

torch.save(
    model.state_dict(),
    MODEL_PATH
)


print()
print("================================")
print("✅ IMPROVED TRAINING COMPLETED!")
print("================================")
print()

print(
    "Model saved at:"
)

print(
    MODEL_PATH
)