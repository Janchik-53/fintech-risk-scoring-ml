import numpy as np


class CustomStandardScaler:
    def __init__(self,eps:float = 1e-8):
        self.eps = eps
        self.mean = None
        self.scale = None#стандартное отклонение

    def fit(self,X: np.ndarray):
        self.mean = np.mean(X,axis = 0)
        self.scale = np.std(X,axis = 0)
        return self

    def transform(self,X: np.ndarray) -> np.ndarray:
        if self.mean is None:
            raise ValueError("Сначала запустите метод fit()")

        return (X - self.mean)/(self.eps + self.scale)

    def fit_transform(self,X: np.ndarray) -> np.ndarray:

        return self.fit(X).transform(X)

