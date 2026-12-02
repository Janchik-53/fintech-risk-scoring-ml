import numpy as np


class CustomLinearRegression:

    def __init__(self, learning_rate=0.01, n_iterations=1000, fit_intercept=True):
        self.lr = learning_rate
        self.n_iterations = n_iterations
        self.fit_intercept = fit_intercept
        self.weights = None
        self.loss_history = []  # Сюда будем сохранять MSE на каждом шаге

    def _add_intercept(self, X):  # Добавляет столбец из единиц слева к матрице X для свободного члена (w0)
        N = X.shape[0]
        ones_column = np.ones((N, 1))
        return np.hstack((ones_column, X))

    def fit(self, X, y):
        if self.fit_intercept:
            X_train = self._add_intercept(X)
        else:
            X_train = X

        N, D = X_train.shape
        self.weights = np.zeros(D)

        for _ in range(self.n_iterations):
            y_pred = X_train @ self.weights
            error = y_pred - y
            mse = np.mean(error ** 2)
            self.loss_history.append(mse)
            gradient = (2 / N) * (X_train.T @ error)
            self.weights = self.weights - self.lr * gradient

        return self

    def predict(self, X):
        if self.weights is None:
            raise ValueError("Модель еще не обучена")

        if self.fit_intercept:
            X_test = self._add_intercept(X)
        else:
            X_test = X

        return X_test @ self.weights()

    @property
    def coef_(self):
        return self.weights[1:] if self.fit_intercept else self.weights

    @property
    def intercept_(self):
        return self.weights[0] if self.fit_intercept else 0.0

