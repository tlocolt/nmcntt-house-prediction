import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import FunctionTransformer, StandardScaler
from function import (OUTPUT_DIRECTION, TARGET, data_clean, data_split,
                      load_raw_data)
def log_distance_process():
    return ColumnTransformer(
        [("log_mrt", FunctionTransformer(np.log1p, feature_names_out="one-to-one"),
          ["mrt_distance"])],
        remainder="passthrough",
        verbose_feature_names_out=False,
    )
def build(use_log_distance=False):
    st = []
    if use_log_distance:
        st.append(("log", log_distance_process()))
    st.append(("scale", StandardScaler()))
    return st
def check_quality(raw):
    print("Missing values per column:")
    print(raw.isna().sum().to_string())
    print("\nDuplicate rows:", raw.drop(columns="No").duplicated().sum())
def check_outliers(train):
    q1 = train[TARGET].quantile(0.25)
    q3 = train[TARGET].quantile(0.75)
    iqr = q3 - q1
    low = q1 - 1.5 * iqr
    high = q3 + 1.5 * iqr
    outliers = train[(train[TARGET] < low) | (train[TARGET] > high)]
    print(f"\nPrice outliers (outside {low:.2f} to {high:.2f}):")
    print(outliers.to_string(index=False))
def draw_charts(train):
    OUTPUT_DIRECTION.mkdir(exist_ok=True)
    plt.figure(figsize=(8, 5))
    plt.scatter(train["mrt_distance"], train[TARGET], s=15)
    plt.title("MRT distance vs house price")
    plt.xlabel("Distance to MRT station (m)")
    plt.ylabel("Price per unit area")
    plt.tight_layout()
    plt.savefig(OUTPUT_DIRECTION / "mrt_vs_price.png")
    plt.close()
    correlation = train.corr()[TARGET].drop(TARGET).sort_values()
    print("\nCorrelation with price (training set):")
    print(correlation.to_string())
    print(f"\nChart saved in: {OUTPUT_DIRECTION}")
def scale_data(X_train, X_test):
    pipeline = Pipeline(build())
    X_train_scaled = pipeline.fit_transform(X_train)   
    X_test_scaled = pipeline.transform(X_test)         
    print("\nAfter scaling (training set):")
    print("Mean:", X_train_scaled.mean(axis=0).round(2))
    print("Std: ", X_train_scaled.std(axis=0).round(2))
    print("Shapes:", X_train_scaled.shape, X_test_scaled.shape)
    return X_train_scaled, X_test_scaled
def show_data(X_train, X_train_scaled, y_train):
    processed = pd.DataFrame(X_train_scaled,
                             columns=X_train.columns,
                             index=X_train.index)
    processed[TARGET] = y_train
    pd.set_option("display.width", 200)
    print("\nBefore scaling:")
    print(X_train.head().to_string())
    print("\nAfter scaling:")
    print(processed.head().round(3).to_string())
    print("Shape:", processed.shape)
    processed.to_csv(OUTPUT_DIRECTION / "train_processed.csv", index=False)
def main():
    raw = load_raw_data()
    check_quality(raw)
    X_train, X_test, y_train, _ = data_split(data_clean(raw))
    train = X_train.assign(**{TARGET: y_train})
    check_outliers(train)
    draw_charts(train)
    X_train_scaled, _ = scale_data(X_train, X_test)
    show_data(X_train, X_train_scaled, y_train)

if __name__ == "__main__":
    main()