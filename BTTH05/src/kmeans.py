import numpy as np

class KMeans:
    def __init__(self, K: int) -> None:
        self.K = K
        self.centroids = []

    def init_centroids(self, X: np.ndarray):
        N = X.shape[0]
        return X[np.random.choice(N, self.K, replace=False)]

    def assign_labels(self, X: np.ndarray):
        N = X.shape[0]
        D = np.zeros((N, self.K))
        for k in range(self.K):
            D[:, k] = np.linalg.norm(X - self.centroids[k], axis=1)
        return np.argmin(D, axis=1)

    def has_converged(self, new_centroids: np.ndarray, centroids: np.ndarray) -> bool:
        return (new_centroids - centroids).sum() == 0

    def update_centroids(self, X: np.ndarray, labels: np.ndarray):
        d = X.shape[1]
        centroids = np.zeros((self.K, d))
        for k in range(self.K):
            Xk = X[labels == k, :]
            if len(Xk) > 0:
                centroids[k] = np.mean(Xk, axis=0)
            else:
                centroids[k] = self.centroids[k]
        return centroids

    def fit(self, X: np.ndarray) -> tuple:
        self.centroids = self.init_centroids(X)

        while True:
            labels = self.assign_labels(X)
            new_centroids = self.update_centroids(X, labels)
            if self.has_converged(new_centroids, self.centroids):
                break
            self.centroids = new_centroids

        return self.centroids, labels