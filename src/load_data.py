from function import data_clean, data_split, load_raw_data

def main():
    raw = load_raw_data()

    print("Raw loaded data:")
    print(raw.to_string(index=False))
    # print(raw.shape)
    
    X_train, X_test, y_train, y_test = data_split(data_clean(raw))
    print(f"\nTraining set: {len(X_train)} rows")
    print(f"Test set: {len(X_test)} rows")


if __name__ == "__main__":
    main()
