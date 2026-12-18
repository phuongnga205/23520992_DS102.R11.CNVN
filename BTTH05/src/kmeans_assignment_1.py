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
    size=200
)

X = np.concatenate([X_1, X_2, X_3], axis=0)
print("Dataset shape:", X.shape)

def compute_loss(X, centroids, labels):
    total = 0.0
    for k in range(len(centroids)):
        Xk = X[labels == k, :]
        if len(Xk) > 0:
            total += np.sum((Xk - centroids[k]) ** 2)
    return total

os.makedirs("Output_Evidence", exist_ok=True)
fig, axes = plt.subplots(2, 2, figsize=(10, 8))
axes = axes.flatten()

seeds = [1, 5, 10, 25]
for idx, seed in enumerate(seeds):
    np.random.seed(seed)
    kmeans = KMeans(K=3)
    centroids, labels = kmeans.fit(X)
    loss = compute_loss(X, centroids, labels)

    print(f"\nRun {idx + 1} (seed={seed}) - Loss J = {loss:.2f}")
    print(centroids)

    ax = axes[idx]
    ax.scatter(X[:, 0], X[:, 1], c=labels, s=15, cmap="viridis", alpha=0.7)
    ax.scatter(centroids[:, 0], centroids[:, 1], c="red", marker="X", s=150)
    ax.set_title(f"Run {idx + 1} (J = {loss:.1f})")

plt.tight_layout()
plt.savefig("Output_Evidence/kmeans_ass1_runs.png", bbox_inches="tight")
plt.show()