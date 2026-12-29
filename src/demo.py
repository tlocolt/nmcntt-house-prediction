from function import MODEL_PATH, FEATURES
import joblib
from KNN import KNN
from preprocess import Scaler
def inp(pt, isInt = False):
    while True:
        text = input(pt).strip()
        try:
            value = int(text) if as_int else float(text)
        except ValueError:
            kind = "a whole number" if isInt else "a number"
            print(f"  Invalid input. Please enter {kind}.")
            continue

        return value
save = joblib.load(MODEL_PATH)
model = save["model"]
scaler = save["scaler"]
print(f"Model loaded from {MODEL_PATH}")

x1 = inp("Transaction date: ")
x2 = inp("Age of the house in years: ")
x3 = inp("Distance to the nearest MRT station in metres: ")
x4 = inp("Number of convenience stores nearby: ", isInt=True)
x5 = inp("Latitude: ")
x6 = inp("Longitude: ")

house = {
    "transaction_date": x1,
    "house_age": x2,
    "mrt_distance": x3,
    "stores_number": x4,
    "latitude": x5,
    "longitude": x6,
}
house_data = [house[f] for f in FEATURES]
price = model.predict(scaler.transform([house_data]))[0]
print(f"\nPredicted price: {price:.2f} currency units per unit of area.")
