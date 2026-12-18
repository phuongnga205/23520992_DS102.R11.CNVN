import numpy as np

class GaussianMixtureModel:
    def __init__(self, K: int, max_iter: int = 100, tol: float = 1e-4, reg: float = 1e-4) -> None:
        self.K = K
        self.max_iter = max_iter
        self.tol = tol
        self.reg = reg
        self.mu = None
        self.sigma = None
        self.pi = None
        self.log_likelihoods = []

    def init_params(self, X: np.ndarray):
        N, d = X.shape
        self.mu = X[np.random.choice(N, self.K, replace=False)].astype(np.float64)
        self.sigma = np.zeros((self.K, d, d))
        for k in range(self.K):
            self.sigma[k] = np.eye(d)
        self.pi = np.ones(self.K) / self.K

    def gaussian_pdf(self, X: np.ndarray, mu: np.ndarray, sigma: np.ndarray) -> np.ndarray:
        d = X.shape[1]
        sigma_reg = sigma + self.reg * np.eye(d)
        det = np.linalg.det(sigma_reg)
        inv = np.linalg.inv(sigma_reg)
        diff = X - mu
        exponent = -0.5 * np.sum((diff @ inv) * diff, axis=1)
        exponent = np.clip(exponent, -500, 0)
        coeff = 1.0 / np.sqrt(((2 * np.pi) ** d) * det)
        return coeff * np.exp(exponent)

    def e_step(self, X: np.ndarray) -> np.ndarray:
        N = X.shape[0]
        gamma = np.zeros((N, self.K))
        for k in range(self.K):
            gamma[:, k] = self.pi[k] * self.gaussian_pdf(X, self.mu[k], self.sigma[k])
        gamma_sum = np.sum(gamma, axis=1, keepdims=True) + 1e-300
        return gamma / gamma_sum

    def m_step(self, X: np.ndarray, gamma: np.ndarray):
        N, d = X.shape
        N_k = np.sum(gamma, axis=0) + 1e-15
        self.pi = N_k / N
        for k in range(self.K):
            self.mu[k] = np.sum(gamma[:, k:k+1] * X, axis=0) / N_k[k]
            diff = X - self.mu[k]
            self.sigma[k] = (diff.T @ (gamma[:, k:k+1] * diff)) / N_k[k] + self.reg * np.eye(d)

    def compute_log_likelihood(self, X: np.ndarray) -> float:
        N = X.shape[0]
        prob = np.zeros((N, self.K))
        for k in range(self.K):
            prob[:, k] = self.pi[k] * self.gaussian_pdf(X, self.mu[k], self.sigma[k])
        return float(np.sum(np.log(np.sum(prob, axis=1) + 1e-300)))

    def fit(self, X: np.ndarray) -> tuple:
        self.init_params(X)
        self.log_likelihoods = []
        prev_ll = None

        for i in range(self.max_iter):
            gamma = self.e_step(X)
            self.m_step(X, gamma)
            ll = self.compute_log_likelihood(X)
            self.log_likelihoods.append(ll)
            if prev_ll is not None and abs(ll - prev_ll) < self.tol:
                break
            prev_ll = ll

        return self.mu, self.sigma, self.pi

    def predict(self, X: np.ndarray) -> np.ndarray:
        gamma = self.e_step(X)
        return np.argmax(gamma, axis=1)