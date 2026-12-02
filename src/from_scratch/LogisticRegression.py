import numpy as np

class CustomLogisticRegression:
    def __init__(self, lr=0.01, n_iters=1000, penalty=None, reg_strength=0.01):
        self.learningrate = lr
        self.n_iterations = n_iters
        self.penalty = penalty
        self.reg_strength = reg_strength
        self.weights = None
        self.b = None
        self.loss_history = []
        # penalty: None, 'l1', 'l2'
        # reg_strength: коэффициент lambda

    def _sigmoid(self, z):
        z = np.clip(z, -500, 500)#влазит с запасом в этом диапазоне,на результат не повлияет будет 1/0 при 500/-500
        return 1/(1 + np.exp(-z))

    def _compute_loss(self, y, y_hat):#np_hat like np_pred
        y_hat = np.clip(y_hat, 1e-15, 1 - 1e-15)
        loss = np.mean(-(y * np.log(y_hat) + (1 - y) * np.log(1 - y_hat)))
        if self.penalty == 'l1':
            reg_loss = self.reg_strength * np.sum(abs(self.weights))#reg * abs(sum(w))

        elif self.penalty == 'l2':
            reg_loss = 0.5 * self.reg_strength * np.sum(self.weights ** 2)# reg/2 * sum(w^2)

        else:
            reg_loss = 0.0

        return loss + reg_loss

        # 2. Базовый LogLoss (среднее по n)
        # 3. Добавь штраф L1 или L2 (только на self.w, без self.b!)


    def fit(self, X, y):
        self.loss_history = []
        N,D = X.shape
        self.weights = np.zeros(D)
        self.b = 0.0

        for _ in range(self.n_iterations):
            z = X @ self.weights + self.b
            y_hat = self._sigmoid(z)

            loss = self._compute_loss(y,y_hat)
            error = y_hat - y

            dw = 1/N * (X.T @ error)
            if self.penalty == 'l1':
                dw += self.reg_strength * np.sign(self.weights) # signum: w>0 = 1,w<0 = -1,w=0 = 0

            elif self.penalty == 'l2':
                dw += self.reg_strength * self.weights

            self.weights -= self.learningrate * dw

            db = np.mean(error)#быстрее чем sum()
            self.b -= self.learningrate * db

            self.loss_history.append(loss)

        # 1. Инициализируй self.w = np.zeros(n_features), self.b = 0.0
        # 2. Цикл по n_iters:
        #    - прямой проход (z -> y_hat)
        #    - расчет градиентов dw и db (с учетом penalty)
        #    - шаг градиентного спуска
        #    - запись лосса в self.loss_history (для проверки сходимости)
        return self

    def predict_proba(self, X):#возвращает верпоятсноть(степень уверенности)
        if self.weights is None:
            raise ValueError("Модель еще не обучена")
        z = X @ self.weights + self.b
        return self._sigmoid(z)

    def predict(self, X, threshold=0.5):#возвращает класс 0/1
        if self.weights is None:
            raise ValueError("Модель еще не обучена")

        return (self.predict_proba(X) >= threshold).astype(int)
