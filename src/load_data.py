from function import data_clean, data_split, load_raw_data

def main():
    raw = load_raw_data()

    print("Raw loaded data:")
    print(raw.to_string(index=False))
    
    
    X_train, X_test, y_train, y_test = data_split(data_clean(raw))
    train = X_train.assign(price=y_train)
    test = X_test.assign(price=y_test)
    print(train.to_string())
    print(test.to_string())


if __name__ == "__main__":
    main()
