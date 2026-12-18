import os
import numpy as np
import matplotlib.pyplot as plt
from src.kmeans import KMeans

np.random.seed(42)

sigma_1 = ((1, 0), (0, 1))
sigma_2 = ((10, 0), (0, 1))

X_1 = np.random.multivariate_normal((2, 2), sigma_1, size=200)
X_2 = np.random.multivariate_normal((8, 3), sigma_1, size=200)
X_3 = np.random.multivariate_normal((3, 6), sigma_2, size=200)

X = np.concatenate([X_1, X_2, X_3], axis=0)
true_labels = np.concatenate([
    np.zeros(200),
    np.ones(200),
    np.full(200, 2)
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

axes[0].scatter(X[:, 0], X[:, 1], c=true_labels, s=15, cmap="viridis", alpha=0.7)
axes[0].set_title("True Distribution (Cluster 3 Elongated)")

axes[1].scatter(X[:, 0], X[:, 1], c=labels, s=15, cmap="viridis", alpha=0.7)
axes[1].scatter(centroids[:, 0], centroids[:, 1], c="red", marker="X", s=150)
axes[1].set_title("K-Means Clustering Result")

plt.tight_layout()
plt.savefig("Output_Evidence/kmeans_ass3_covariance.png", bbox_inches="tight")
plt.show()