import joblib
from preprocess import Scaler
from function import (FEATURES, MODEL_PATH, OUTPUT_DIRECTION,
                      data_clean, data_split, load_raw_data)
from KNN import KNN
SCORING = {
    "MAE": "neg_mean_absolute_error",
    "RMSE": "neg_root_mean_squared_error",
    "R2": "r2",
}
def main():
    raw = load_raw_data()
    cleaned = data_clean(raw) 
    scaler = Scaler()
    scaled = cleaned.copy()
    scaled[FEATURES] = scaler.fit_transform(cleaned[FEATURES])
    X_train, _, y_train, _ = data_split(scaled)
    models = KNN(k = 150)
    result_model = models.fit(X_train, y_train)
    OUTPUT_DIRECTION.mkdir(exist_ok = True)
    MODEL_PATH.parent.mkdir(parents=True, exist_ok=True)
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
