from PIL import Image
import matplotlib.pyplot as plt
import os

image_path = "../dataset/images/train"
mask_path = "../dataset/masks/train"

image_file = sorted(os.listdir(image_path))[0]
mask_file = sorted(os.listdir(mask_path))[0]

image = Image.open(os.path.join(image_path, image_file))
mask = Image.open(os.path.join(mask_path, mask_file))

print("Image:", image_file)
print("Mask :", mask_file)
print("Image size:", image.size)
print("Mask size :", mask.size)

plt.figure(figsize=(10, 5))

plt.subplot(1, 2, 1)
plt.imshow(image)
plt.title("Satellite Image")
plt.axis("off")

plt.subplot(1, 2, 2)
plt.imshow(mask)
plt.title("Oil Spill Mask")
plt.axis("off")

plt.show()