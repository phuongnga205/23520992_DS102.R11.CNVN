import os
import numpy as np
import matplotlib.pyplot as plt
from src.kmeans import KMeans

np.random.seed(42)

X_1 = np.random.multivariate_normal(
    (2, 2),
    ((1, 0), (0, 1)),
    size=200
)
X_2 = np.random.multivariate_normal(
    (8, 3),
    ((1, 0), (0, 1)),
    size=200
)
X_3 = np.random.multivariate_normal(
    (3, 6),
    ((1, 0), (0, 1)),
    size=1000
)

X = np.concatenate([X_1, X_2, X_3], axis=0)
true_labels = np.concatenate([
    np.zeros(len(X_1)),
    np.ones(len(X_2)),
    np.full(len(X_3), 2)
])
print("Dataset shape:", X.shape)

kmeans = KMeans(K=3)
centroids, labels = kmeans.fit(X)
print("Centroids:")
print(centroids)
for k in range(3):
    print(f"Cluster {k} size:", np.sum(labels == k))

os.makedirs("Output_Evidence", exist_ok=True)
fig, axes = plt.subplots(1, 2, figsize=(11, 4.5))

axes[0].scatter(X[:, 0], X[:, 1], c=true_labels, s=15, cmap="viridis", alpha=0.6)
axes[0].set_title("True Distribution (200 - 200 - 1000)")

axes[1].scatter(X[:, 0], X[:, 1], c=labels, s=15, cmap="viridis", alpha=0.6)
axes[1].scatter(centroids[:, 0], centroids[:, 1], c="red", marker="X", s=150)
axes[1].set_title("K-Means Clustering Result")

plt.tight_layout()
plt.savefig("Output_Evidence/kmeans_ass2_sizes.png", bbox_inches="tight")
plt.show()