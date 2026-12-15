import pandas as pd
import numpy as np
from collections import Counter
import math
import joblib
from sklearn.dummy import DummyRegressor
from sklearn.pipeline import Pipeline
from preprocess import build
from function import (FEATURES, MODEL_PATH, OUTPUT_DIRECTION,
                      data_clean, data_split, load_raw_data)
SCORING = {
    "MAE": "neg_mean_absolute_error",
    "RMSE": "neg_root_mean_squared_error",
    "R2": "r2",
}
class KNN:
    def __init__(self, k = 5):
        self.k = k
    def fit(self, X, y):
        self.X_train = X
        self.y_train = y
    def euclidean_distance(self, x1, x2):
        return math.sqrt(sum(x1 - x2) ** 2)
    def predict(self, X):
        y_pred = [self.predict(x) for x in X]
        return np.array(y_pred)
    def _predict_(self, x):
        distances = [self.euclidean_distance(x, x_train) for x_train in self.X_train]
        k_id = np.argsort(distances)[:self.k]
        k_neighbors = [self.y_train[i] for i in k_id]
        return Counter(k_neighbors).most_common(1)[0][0]
def make_pipeline(model): 
    return Pipeline(build() + [("model", model)])
def main():
    X_train, _, y_train, _ = data_split(data_clean(load_raw_data()))
    models = {
        "baseline": make_pipeline(DummyRegressor(strategy = "mean")),
        "KNN": make_pipeline(KNN()),
    }
    result_model = models["KNN"].fit(X_train, y_train)
    OUTPUT_DIRECTION.mkdir(exist_ok = True)
    MODEL_PATH.parent.mkdir(parents=True, exist_ok=True)
    joblib.dump({
        "name": "KNN",
        "model": result_model,
        "ranges": {feature: (X_train[feature].min(), X_train[feature].max()) 
                   for feature in FEATURES},
        "medians": X_train.median().to_dict(),
    }, MODEL_PATH)
    print(f"Model saved to {MODEL_PATH}")

if __name__ == "__main__":
    main()
