import numpy as np
from sklearn.base import BaseEstimator, ClassifierMixin


class CustomLogisticRegression(BaseEstimator, ClassifierMixin):

    def __init__(self, lr=0.01, n_iters=1000, penalty=None, reg_strength=0.01):
        self.lr = lr
        self.n_iters = n_iters
        self.penalty = penalty
        self.reg_strength = reg_strength

    def _sigmoid(self, z):
        z = np.clip(z, -500, 500)
        return 1.0 / (1.0 + np.exp(-z))

    def _compute_loss(self, y, y_hat, N):
        y_hat = np.clip(y_hat, 1e-15, 1.0 - 1e-15)
        loss = np.mean(-(y * np.log(y_hat) + (1.0 - y) * np.log(1.0 - y_hat)))

        if self.penalty == "l1":
            reg_loss = (self.reg_strength / N) * np.sum(np.abs(self.weights))
        elif self.penalty == "l2":
            reg_loss = (0.5 * self.reg_strength / N) * np.sum(self.weights**2)
        else:
            reg_loss = 0.0

        return loss + reg_loss

    def fit(self, X, y):
        X = np.asarray(X, dtype=np.float64)
        y = np.asarray(y, dtype=np.float64)
        N, D = X.shape

        self.classes_ = np.unique(y)
        self.loss_history = []
        self.weights = np.zeros(D, dtype=np.float64)
        self.b = 0.0

        for _ in range(self.n_iters):
            z = X @ self.weights + self.b
            y_hat = self._sigmoid(z)

            loss = self._compute_loss(y, y_hat, N)
            error = y_hat - y

            dw = (1.0 / N) * (X.T @ error)
            if self.penalty == "l1":
                dw += (self.reg_strength / N) * np.sign(self.weights)
            elif self.penalty == "l2":
                dw += (self.reg_strength / N) * self.weights

            self.weights -= self.lr * dw
            self.b -= self.lr * np.mean(error)

            self.loss_history.append(loss)

        return self

    def predict_proba(self, X):
        if not hasattr(self, "weights"):
            raise ValueError("Модель еще не обучена")
        X = np.asarray(X, dtype=np.float64)
        p1 = self._sigmoid(X @ self.weights + self.b)
        return np.column_stack([1.0 - p1, p1])

    def predict(self, X, threshold=0.5):
        return (self.predict_proba(X)[:, 1] >= threshold).astype(int)