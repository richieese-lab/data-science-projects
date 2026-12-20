from pathlib import Path
import tkinter as tk
from tkinter import messagebox
import numpy as np
import joblib
from sklearn.datasets import fetch_california_housing
from sklearn.preprocessing import StandardScaler

model_path = Path(__file__).resolve().parent / "xgb_california_final.pkl"
model = joblib.load(model_path)
data = fetch_california_housing()
scaler = StandardScaler()
scaler.fit(data.data)

fields = [
    ("Median Income (MedInc)", "3.87"),
    ("House Age (HouseAge)", "28.0"),
    ("Average Rooms (AveRooms)", "5.43"),
    ("Average Bedrooms (AveBedrms)", "1.10"),
    ("Population", "1425.0"),
    ("Average Occupancy (AveOccup)", "3.07"),
    ("Latitude", "35.63"),
    ("Longitude", "-119.57"),
]

root = tk.Tk()
root.title("California Housing Price Prediction")
root.resizable(False, False)

frame = tk.Frame(root, padx=20, pady=20)
frame.pack()

entries = []
for row, (label_text, default_value) in enumerate(fields):
    tk.Label(frame, text=label_text, anchor="w").grid(row=row, column=0, sticky="w", pady=4, padx=(0, 12))
    entry = tk.Entry(frame, width=20)
    entry.insert(0, default_value)
    entry.grid(row=row, column=1, pady=4)
    entries.append(entry)

result_var = tk.StringVar(value="Predicted House Price: -")

def predict():
    try:
        values = [float(entry.get()) for entry in entries]
    except ValueError:
        messagebox.showerror("Input Error", "Masukkan angka yang valid pada semua kolom.")
        return

    features = np.array([values])
    scaled_features = scaler.transform(features)
    prediction = model.predict(scaled_features)
    predicted_price = float(prediction[0]) * 100000
    result_var.set(f"Predicted House Price: ${predicted_price:,.2f}")

tk.Button(frame, text="Predict Price", command=predict, width=20).grid(
    row=len(fields), column=0, columnspan=2, pady=(14, 10)
)
tk.Label(frame, textvariable=result_var, font=("Arial", 11, "bold")).grid(
    row=len(fields) + 1, column=0, columnspan=2
)

root.mainloop()
