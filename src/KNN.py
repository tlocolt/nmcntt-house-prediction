import numpy as np

class KNN:
    def __init__(self, k = 5):
        self.k = k

    def fit(self, X, y):
        self.X_train = np.asarray(X, dtype=float)
        self.y_train = np.asarray(y, dtype=float)
        return self

    def euclidean_distance(self, x1, x2):
        return np.sqrt(np.sum((x1 - x2) ** 2))

    def predict(self, X):
        X = np.asarray(X, dtype=float)
        return np.array([self._predict_(x) for x in X])

    def _predict_(self, x):
        distances = [self.euclidean_distance(x, x_train) for x_train in self.X_train]
        k_id = np.argsort(distances)[:self.k]
        return self.y_train[k_id].mean()