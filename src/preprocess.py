import pandas as pd
import numpy as np
from function import (OUTPUT_DIRECTION, TARGET, data_clean, data_split, load_raw_data)
#define scaler
class Scaler:
    def fit(self, X, y=None):
        X = np.asarray(X, dtype=float)
        self.minv = np.nanmin(X, axis=0)
        self.maxv = np.nanmax(X, axis=0)
        value_range = self.maxv - self.minv
        self.range = np.where(value_range == 0, 1.0, value_range)
        return self
    def transform(self, X):
        X = np.asarray(X, dtype=float)
        return (X - self.minv) / self.range
    def fit_transform(self, X, y=None):
        return self.fit(X, y).transform(X)
def build(): 
    return [("scale", Scaler())]
def main():
    raw = load_raw_data()
    X_train, X_test, y_train, y_test = data_split(data_clean(raw))
    train = X_train.assign(**{TARGET: y_train}) 
    #scale the features, rebuild data and export them
    scaler = Scaler()
    X_train_scaled = scaler.fit_transform(X_train)   
    X_test_scaled = scaler.transform(X_test)  
    scaler2 = Scaler() 
    y_train_scaled = scaler2.fit_transform(np.array(y_train).reshape(-1, 1))
    y_test_scaled = scaler2.transform(np.array(y_test).reshape(-1, 1))    
    train_processed = pd.DataFrame(X_train_scaled,
                                   columns = X_train.columns,
                                   index = X_train.index)
    train_processed[TARGET] = y_train_scaled  
    test_processed = pd.DataFrame(X_test_scaled,
                                  columns = X_test.columns,
                                  index = X_test.index)
    test_processed[TARGET] = y_test_scaled
    pd.set_option("display.width", 200) 
    print("\nPreprocessed training data:")
    print(train_processed.round(3).to_string(index = False))
    print("Shape:", train_processed.shape) 
    print("\nPreprocessed test data:")
    print(test_processed.round(3).to_string(index = False))
    print("Shape:", test_processed.shape) 
    train_processed.to_csv(OUTPUT_DIRECTION / "train_processed.csv", index = False)
    test_processed.to_csv(OUTPUT_DIRECTION / "test_processed.csv", index = False)

if __name__ == "__main__":
    main()
