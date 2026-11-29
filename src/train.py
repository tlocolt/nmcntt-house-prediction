import pandas as pd
import joblib
from sklearn.dummy import DummyRegressor
from sklearn.linear_model import Lasso, LinearRegression, Ridge
from sklearn.model_selection import GridSearchCV, KFold, cross_validate
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import PolynomialFeatures, StandardScaler
from preprocess import build
from function import (FEATURES, MODEL_PATH, OUTPUT_DIRECTION,
                      data_clean, data_split, load_raw_data)
SCORING = {
    "MAE": "neg_mean_absolute_error",
    "RMSE": "neg_root_mean_squared_error",
    "R2": "r2",
}
def make_pipeline(model): 
    return Pipeline(build() + [("model", model)])

def compare(models, X, y, folds):
    rows = []
    for name, model in models.items():
        scores = cross_validate(model, X, y, cv = folds, scoring = SCORING)
        rows.append({
            "model": name,
            "MAE": -scores["test_MAE"].mean(),
            "RMSE": -scores["test_RMSE"].mean(),
            "R2": scores["test_R2"].mean(),
        })
    return pd.DataFrame(rows)
def coefficient_table(pipeline):
    scaler = pipeline.named_steps["scale"]
    regression = pipeline.named_steps["model"]
    return pd.DataFrame({
        "feature": FEATURES, 
        "coef_per_std": regression.coef_, 
        "coef_per_unit": regression.coef_ / scaler.scale_,
    })
def main():
    X_train, _, y_train, _ = data_split(data_clean(load_raw_data()))
    folds = KFold(n_splits = 5, shuffle = True, random_state = 42)
    models = {
        "baseline": make_pipeline(DummyRegressor(strategy = "mean")),
        "linear_regression": make_pipeline(LinearRegression()),
    }
    result = compare(models, X_train, y_train, folds)
    result_model = models["linear_regression"].fit(X_train, y_train)
    coefficient = coefficient_table(result_model)
    OUTPUT_DIRECTION.mkdir(exist_ok = True)
    result.to_csv(OUTPUT_DIRECTION / "week3_csv_result.csv", index = False)
    coefficient.to_csv(OUTPUT_DIRECTION / "week3_coefficient.csv", index = False)
    MODEL_PATH.parent.mkdir(parents=True, exist_ok=True)
    joblib.dump({
        "name": "linear_regression",
        "model": result_model,
        "ranges": {feature: (X_train[feature].min(), X_train[feature].max()) 
                   for feature in FEATURES},
        "medians": X_train.median().to_dict(),
    }, MODEL_PATH)
    print(f"Model saved to {MODEL_PATH}")

if __name__ == "__main__":
    main()
