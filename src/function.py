from pathlib import Path
import pandas as pd
from sklearn.model_selection import train_test_split
#define paths and columns
ROOT = Path(__file__).resolve().parent.parent
DATA_PATH = ROOT / "data" / "real_estate.csv"
MODEL_PATH = ROOT / "model" / "model.joblib"
OUTPUT_DIRECTION = ROOT / "outputs"
COLUMNS = {
    "X1 transaction date": "transaction_date",
    "X2 house age": "house_age",
    "X3 distance to the nearest MRT station": "mrt_distance",
    "X4 number of convenience stores": "stores_number",
    "X5 latitude": "latitude",
    "X6 longitude": "longitude",
    "Y house price of unit area": "price"
}
TARGET = "price"
FEATURES = [name for name in COLUMNS.values() if name != TARGET]
#define functions using for loading, cleaning and splitting data
def load_raw_data(path = DATA_PATH):
    if not Path(path).exists():
        raise SystemError(f"Data file not found: {path}")
    return pd.read_csv(path)

def data_clean(raw):
    missing_data = [col for col in COLUMNS if col not in raw.columns]
    if missing_data:
        raise ValueError(f"The CSV file is missing columns: {missing_data}")
    data = raw[list(COLUMNS)].rename(columns = COLUMNS)
    return data.dropna().drop_duplicates().reset_index(drop = True)

def data_split(data):
    return train_test_split(
        data[FEATURES],
        data[TARGET],
        test_size = 0.2,
        random_state = 42
    )
