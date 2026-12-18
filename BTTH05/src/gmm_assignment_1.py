import os
import numpy as np
import matplotlib.pyplot as plt
from src.gmm import GaussianMixtureModel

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

gmm = GaussianMixtureModel(K=3, max_iter=100, tol=1e-4)
mu, sigma, pi = gmm.fit(X)
labels = gmm.predict(X)

print("Converged after iterations:", len(gmm.log_likelihoods))
print("Estimated means (mu):")
print(mu)
print("Estimated mixing coefficients (pi):")
print(pi)
print("Estimated covariances (sigma):")
for k in range(3):
    print(f"Cluster {k}:")
    print(sigma[k])

os.makedirs("Output_Evidence", exist_ok=True)

fig, axes = plt.subplots(1, 2, figsize=(11, 4.5))
axes[0].scatter(X[:, 0], X[:, 1], c=true_labels, s=15, cmap="viridis", alpha=0.7)
axes[0].set_title("True Distribution")

axes[1].scatter(X[:, 0], X[:, 1], c=labels, s=15, cmap="viridis", alpha=0.7)
axes[1].scatter(mu[:, 0], mu[:, 1], c="red", marker="X", s=150)
axes[1].set_title("GMM Clustering Result (EM)")

plt.tight_layout()
plt.savefig("Output_Evidence/gmm_ass1_result.png", bbox_inches="tight")
plt.show()

plt.figure(figsize=(6, 4))
plt.plot(gmm.log_likelihoods)
plt.xlabel("Iteration")
plt.ylabel("Log-Likelihood")
plt.title("GMM EM Training Log-Likelihood")
plt.savefig("Output_Evidence/gmm_ass1_loglikelihood.png", bbox_inches="tight")
plt.show()