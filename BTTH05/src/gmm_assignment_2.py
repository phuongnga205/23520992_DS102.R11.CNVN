import os
import cv2
import numpy as np
import matplotlib.pyplot as plt
from src.gmm import GaussianMixtureModel

np.random.seed(42)

img_bgr = cv2.imread("data/sample.png")
img_rgb = cv2.cvtColor(img_bgr, cv2.COLOR_BGR2RGB)

max_side = 250
h, w, c = img_rgb.shape
if max(h, w) > max_side:
    scale = max_side / max(h, w)
    img_rgb = cv2.resize(img_rgb, (int(w * scale), int(h * scale)))

h, w, c = img_rgb.shape
pixels = img_rgb.reshape(-1, 3).astype(np.float64) / 255.0

gmm = GaussianMixtureModel(K=2, max_iter=50, tol=1e-3, reg=1e-3)
gmm.fit(pixels)
labels = gmm.predict(pixels)
label_map = labels.reshape(h, w)

border_labels = np.concatenate([
    label_map[0, :],
    label_map[-1, :],
    label_map[:, 0],
    label_map[:, -1]
])
bg_cluster = np.bincount(border_labels).argmax()

fg_mask = (label_map != bg_cluster).astype(np.uint8)

result_img = img_rgb.copy()
result_img[fg_mask == 0] = 255

os.makedirs("Output_Evidence", exist_ok=True)
fig, axes = plt.subplots(1, 3, figsize=(12, 4))

axes[0].imshow(img_rgb)
axes[0].set_title("Original Image")
axes[0].axis("off")

axes[1].imshow(fg_mask, cmap="gray")
axes[1].set_title("Foreground Mask")
axes[1].axis("off")

axes[2].imshow(result_img)
axes[2].set_title("Background Removed")
axes[2].axis("off")

plt.tight_layout()
plt.savefig("Output_Evidence/gmm_ass2_background_removal.png", bbox_inches="tight")
plt.show()