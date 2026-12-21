import joblib
from preprocess import Scaler
from function import (FEATURES, MODEL_PATH, OUTPUT_DIRECTION,
                      data_clean, data_split, load_raw_data)
from KNN import KNN
import numpy as np

def main():
    raw = load_raw_data()
    cleaned = data_clean(raw) 
    scaler = Scaler()
    scaled = cleaned.copy()
    scaled[FEATURES] = scaler.fit_transform(cleaned[FEATURES])
    X_train, X_test, y_train, y_test = data_split(scaled)
    models = KNN(k = 18)
    result_model = models.fit(X_train, y_train)
    OUTPUT_DIRECTION.mkdir(exist_ok = True)
    MODEL_PATH.parent.mkdir(parents=True, exist_ok=True)

    karray = [i for i in range(1, 21)]
    results = []
    for i in karray:
        md = KNN(k = i)
        res = md.fit(X_train, y_train)
        y_train_pred = res.predict(X_train)
        y_test_pred = res.predict(X_test)
        test_err = y_test - y_test_pred
        test_err2 = test_err ** 2
        mse_test = np.mean(test_err2)
        rmse_test = np.sqrt(mse_test)
        train_err = y_train - y_train_pred
        train_err2 = train_err ** 2
        mse_train = np.mean(train_err2)
        rmse_train = np.sqrt(mse_train)
        results.append((i, mse_train, rmse_train, mse_test, rmse_test))
    print(f"{'k':>5} | {'RMSE train':>12} | {'RMSE test':>12}")
    print("-" * 70)
    for k, _, rtr, _, rte in results:
        print(f"{k:>5} | {rtr:>12.4f} | {rte:>12.4f}")

    best = min(results, key = lambda r: r[4])
    print(f"\nBest k = {best[0]} (RMSE test = {best[4]:.4f})")

    joblib.dump({
        "name": "KNN",
        "model": result_model,
        "scaler": scaler,
        "ranges": {f: (float(cleaned[f].min()), float(cleaned[f].max())) for f in FEATURES},
        "medians": cleaned[FEATURES].median().to_dict(),
    }, MODEL_PATH)
    print(f"Model saved to {MODEL_PATH}")

if __name__ == "__main__":
    main()
