import os

# Dataset paths
images_train = "../dataset/images/train"
images_val = "../dataset/images/val"

masks_train = "../dataset/masks/train"
masks_val = "../dataset/masks/val"


def get_files(folder):
    return [
        f for f in os.listdir(folder)
        if not f.startswith(".")
        and os.path.isfile(os.path.join(folder, f))
    ]


# Get files
train_images = get_files(images_train)
val_images = get_files(images_val)

train_masks = get_files(masks_train)
val_masks = get_files(masks_val)


print("===== OCEANTRACE DATASET CHECK =====")

print("\nTRAIN")
print("Images :", len(train_images))
print("Masks  :", len(train_masks))

print("\nVALIDATION")
print("Images :", len(val_images))
print("Masks  :", len(val_masks))


# Check filename matching
train_image_names = {os.path.splitext(f)[0] for f in train_images}
train_mask_names = {os.path.splitext(f)[0] for f in train_masks}

val_image_names = {os.path.splitext(f)[0] for f in val_images}
val_mask_names = {os.path.splitext(f)[0] for f in val_masks}


print("\n===== FILENAME MATCHING =====")

missing_train_masks = train_image_names - train_mask_names
missing_train_images = train_mask_names - train_image_names

missing_val_masks = val_image_names - val_mask_names
missing_val_images = val_mask_names - val_image_names


print("Training images without masks:", len(missing_train_masks))
print("Training masks without images:", len(missing_train_images))

print("Validation images without masks:", len(missing_val_masks))
print("Validation masks without images:", len(missing_val_images))


if (
    len(train_images) == len(train_masks)
    and len(val_images) == len(val_masks)
    and not missing_train_masks
    and not missing_train_images
    and not missing_val_masks
    and not missing_val_images
):
    print("\n✅ DATASET LOOKS CORRECT!")
else:
    print("\n⚠️ DATASET NEEDS CHECKING.")