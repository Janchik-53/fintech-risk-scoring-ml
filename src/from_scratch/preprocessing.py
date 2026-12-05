import numpy as np
from sklearn.base import BaseEstimator, TransformerMixin


class CustomStandardScaler(BaseEstimator, TransformerMixin):

    def __init__(self, eps: float = 1e-8):
        self.eps = eps

    def fit(self, X: np.ndarray, y=None):
        X = np.asarray(X, dtype=np.float64)
        self.mean_ = np.mean(X, axis=0)
        self.scale_ = np.std(X, axis=0)
        return self

    def transform(self, X: np.ndarray) -> np.ndarray:
        if not hasattr(self, "mean_"):
            raise ValueError("Сначала запустите метод fit()")
        X = np.asarray(X, dtype=np.float64)
        return (X - self.mean_) / (self.eps + self.scale_)

