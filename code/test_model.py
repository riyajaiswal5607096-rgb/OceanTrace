import os
import cv2
import numpy as np
import torch
import segmentation_models_pytorch as smp


# ==============================
# PATHS
# ==============================

BASE_DIR = os.path.dirname(
    os.path.dirname(
        os.path.abspath(__file__)
    )
)

MODEL_PATH = os.path.join(
    BASE_DIR,
    "oil_spill_model.pth"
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
# DEVICE
# ==============================

device = torch.device(
    "cuda" if torch.cuda.is_available() else "cpu"
)

print("Device:", device)


# ==============================
# MODEL
# ==============================

model = smp.Unet(
    encoder_name="resnet18",
    encoder_weights=None,
    in_channels=1,
    classes=1
)

model.load_state_dict(
    torch.load(
        MODEL_PATH,
        map_location=device
    )
)

model = model.to(device)
model.eval()

print("✅ Model loaded successfully")


# ==============================
# GET VALIDATION IMAGES
# ==============================

images = sorted([
    f for f in os.listdir(VAL_IMAGES)
    if f.lower().endswith(
        (".png", ".jpg", ".jpeg", ".tif", ".tiff")
    )
])

print(
    "Validation images available:",
    len(images)
)

TEST_COUNT = min(100, len(images))

print()
print("Starting validation...")
print()


# ==============================
# IOU FUNCTION
# ==============================

def calculate_iou(prediction, actual):

    prediction = prediction.astype(bool)
    actual = actual.astype(bool)

    intersection = np.logical_and(
        prediction,
        actual
    ).sum()

    union = np.logical_or(
        prediction,
        actual
    ).sum()

    if union == 0:
        return 1.0 if intersection == 0 else 0.0

    return intersection / union


# ==============================
# VALIDATION
# ==============================

ious = []
spill_areas = []

with torch.no_grad():

    for i in range(TEST_COUNT):

        image_name = images[i]

        image_path = os.path.join(
            VAL_IMAGES,
            image_name
        )

        mask_path = os.path.join(
            VAL_MASKS,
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

        if image is None or mask is None:
            print(
                "Skipping:",
                image_name
            )
            continue

        image = cv2.resize(
            image,
            (256, 256)
        )

        mask = cv2.resize(
            mask,
            (256, 256)
        )

        image_normalized = (
            image.astype(np.float32) / 255.0
        )

        tensor = torch.tensor(
            image_normalized
        ).unsqueeze(0).unsqueeze(0)

        tensor = tensor.to(device)

        prediction = model(tensor)

        prediction = torch.sigmoid(
            prediction
        )

        prediction = prediction.squeeze().cpu().numpy()

        predicted_mask = (
            prediction > 0.5
        ).astype(np.uint8)

        actual_mask = (
            mask > 127
        ).astype(np.uint8)

        iou = calculate_iou(
            predicted_mask,
            actual_mask
        )

        spill_area = (
            predicted_mask.sum()
            /
            predicted_mask.size
            *
            100
        )

        ious.append(iou)
        spill_areas.append(spill_area)

        if (i + 1) % 10 == 0:

            current_mean = np.mean(ious)

            print(
                f"Tested {i + 1}/{TEST_COUNT} images "
                f"| Current Mean IoU: {current_mean:.4f}"
            )


# ==============================
# RESULTS
# ==============================

mean_iou = np.mean(ious)
minimum_iou = np.min(ious)
maximum_iou = np.max(ious)
average_spill_area = np.mean(spill_areas)


print()
print("========================================")
print("        VALIDATION RESULTS")
print("========================================")
print()

print(
    "Images successfully tested:",
    len(ious)
)

print(
    f"Mean IoU: {mean_iou:.4f}"
)

print(
    f"Minimum IoU: {minimum_iou:.4f}"
)

print(
    f"Maximum IoU: {maximum_iou:.4f}"
)

print(
    f"Average predicted spill area: "
    f"{average_spill_area:.2f}%"
)

print()
print("========================================")
print("✅ VALIDATION COMPLETED!")
print("========================================")