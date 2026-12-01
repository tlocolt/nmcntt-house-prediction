import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import pandas as pd
from sklearn.preprocessing import StandardScaler

from function import (OUTPUT_DIRECTION, TARGET, data_clean, data_split,
                      load_raw_data)
def build(): 
    return [("scale", StandardScaler())]
def main():
    raw = load_raw_data()
    #print missing values and duplicates
    print("Missing values:", raw.isna().sum().sum())
    print("Duplicate rows:", raw.drop(columns = "No").duplicated().sum())
    X_train, X_test, y_train, y_test = data_split(data_clean(raw))
    train = X_train.assign(**{TARGET: y_train}) 
    #using the first quartile and third quartile to find outliers
    q1 = train[TARGET].quantile(0.25)
    q3 = train[TARGET].quantile(0.75)
    iqr = q3 - q1
    outliers = train[(train[TARGET] < q1 - 1.5 * iqr) | (train[TARGET] > q3 + 1.5 * iqr)]
    print("\nOutlier prices:", outliers[TARGET].tolist()) 
    #calculate the correlation
    print("\nCorrelation with price:")
    print(train.corr()[TARGET].drop(TARGET).sort_values().round(2).to_string())
    #generate and export figure
    OUTPUT_DIRECTION.mkdir(exist_ok = True)
    plt.scatter(train["mrt_distance"], train[TARGET], s = 15)
    plt.title("MRT distance vs house price")
    plt.xlabel("Distance to MRT station (m)")
    plt.ylabel("Price per unit area")
    plt.savefig(OUTPUT_DIRECTION / "mrt_vs_price.png")
    plt.close() 
    #scale the features, rebuild data and export them
    scaler = StandardScaler()
    X_train_scaled = scaler.fit_transform(X_train)   
    X_test_scaled = scaler.transform(X_test)       
    train_processed = pd.DataFrame(X_train_scaled,
                                   columns = X_train.columns,
                                   index = X_train.index)
    train_processed[TARGET] = y_train  
    mask = train_processed[TARGET].between(q1 - 1.5 * iqr, q3 + 1.5 * iqr)
    train_processed = train_processed[mask]
    test_processed = pd.DataFrame(X_test_scaled,
                                  columns = X_test.columns,
                                  index = X_test.index)
    test_processed[TARGET] = y_test 
    pd.set_option("display.width", 200) 
    print("\nPreprocessed training data:")
    print(train_processed.round(3).to_string())
    print("Shape:", train_processed.shape) 
    print("\nPreprocessed test data:")
    print(test_processed.round(3).to_string())
    print("Shape:", test_processed.shape) 
    train_processed.to_csv(OUTPUT_DIRECTION / "train_processed.csv", index = False)
    test_processed.to_csv(OUTPUT_DIRECTION / "test_processed.csv", index = False)

if __name__ == "__main__":
    main()
