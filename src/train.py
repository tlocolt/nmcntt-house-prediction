import joblib
from preprocess import Scaler
from function import (FEATURES, MODEL_PATH, OUTPUT_DIRECTION,
                      data_clean, data_split, load_raw_data)
from KNN import KNN
import numpy as np
import pandas as pd
from function import TARGET
def main():
    raw = load_raw_data()
    cleaned = data_clean(raw) 
    scaler = Scaler()
    y_scaler = Scaler()
    scaled = cleaned.astype(float)
    scaled[FEATURES] = scaler.fit_transform(cleaned[FEATURES])
    scaled[TARGET] = y_scaler.fit_transform(cleaned[TARGET])
    X_train, X_test, y_train, y_test = data_split(scaled)
    
    karray = [1, 3, 5, 7, 9, 11, 13, 15, 17, 19, 21, 23, 25, 31, 37, 41, 43, 51]
    results = []
    for i in karray:
        md = KNN(k = i)
        res = md.fit(X_train, y_train) 
        y_test_pred = res.predict(X_test)
        test_err = y_test - y_test_pred
        test_err2 = test_err ** 2
        mse_test = np.mean(test_err2)
        rmse_test = np.sqrt(mse_test) 
        results.append((i, mse_test, rmse_test))
    print(f"{'k':>5} | {'RMSE':>12}")
    print("-" * 60)
    for k, _, rmse_t in results:
        print(f"{k:>5} | {rmse_t:>12.4f}")

    best = min(results, key = lambda r: r[2])
    print(f"\nBest k = {best[0]} (RMSE = {best[2]:.4f})")
    
    models = KNN(k = best[0])
    result_model = models.fit(X_train, y_train)
    MODEL_PATH.parent.mkdir(parents=True, exist_ok=True)
    joblib.dump({
        "name": "KNN",
        "model": result_model,
        "scaler": scaler,
        "y_scaler": y_scaler,
        "ranges": {f: (float(cleaned[f].min()), float(cleaned[f].max())) for f in FEATURES},
        "medians": cleaned[FEATURES].median().to_dict(),
    }, MODEL_PATH)
    print(f"Model saved to {MODEL_PATH}")

if __name__ == "__main__":
    main()
