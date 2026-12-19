import os
import json

# keep TensorFlow quiet in the logs
os.environ.setdefault("TF_CPP_MIN_LOG_LEVEL", "2")

import joblib
import numpy as np
import pandas as pd
from flask import Flask, render_template, request

from tensorflow import keras

app = Flask(__name__)

BASE_DIR = os.path.dirname(os.path.abspath(__file__))
MODEL_DIR = os.path.join(BASE_DIR, "model")

# load the saved model and the preprocessing objects once, when the app starts
model = keras.models.load_model(os.path.join(MODEL_DIR, "ann_model.keras"))
scaler = joblib.load(os.path.join(MODEL_DIR, "scaler.pkl"))
with open(os.path.join(MODEL_DIR, "meta.json")) as f:
    meta = json.load(f)

FEATURE_COLUMNS = meta["feature_columns"]
SUMMARY_OPTIONS = meta["summary_options"]
PRECIP_OPTIONS = meta["precip_options"]

# the numeric inputs on the form: (field name, label, min, max, hint)
NUMERIC_FIELDS = [
    ("humidity", "Humidity", 0, 1, "between 0 and 1, e.g. 0.75"),
    ("wind_speed", "Wind speed (km/h)", 0, 100, "0 to 100"),
    ("wind_bearing", "Wind bearing (degrees)", 0, 360, "0 to 360"),
    ("visibility", "Visibility (km)", 0, 20, "0 to 20"),
    ("pressure", "Pressure (millibars)", 900, 1100, "900 to 1100"),
    ("month", "Month", 1, 12, "1 to 12"),
    ("hour", "Hour of day", 0, 23, "0 to 23"),
]


def validate(form):
    """Check the form. Returns (cleaned_values, list_of_errors)."""
    values = {}
    errors = []

    for name, label, low, high, _ in NUMERIC_FIELDS:
        raw = form.get(name, "").strip()
        if raw == "":
            errors.append(f"{label} is empty.")
            continue
        try:
            num = float(raw)
        except ValueError:
            errors.append(f"{label} must be a number.")
            continue
        if num != num or num in (float("inf"), float("-inf")):
            errors.append(f"{label} must be a normal number.")
            continue
        if not (low <= num <= high):
            errors.append(f"{label} must be between {low} and {high}.")
            continue
        values[name] = num

    summary = form.get("summary", "")
    if summary not in SUMMARY_OPTIONS:
        errors.append("Please choose a weather summary from the list.")
    else:
        values["summary"] = summary

    precip = form.get("precip", "")
    if precip not in PRECIP_OPTIONS:
        errors.append("Please choose a precipitation type from the list.")
    else:
        values["precip"] = precip

    return values, errors


def predict_temperature(v):
    """Build the row exactly like in training, scale it, and ask the ANN."""
    row = {
        "Humidity": v["humidity"],
        "Wind Speed (km/h)": v["wind_speed"],
        "Wind Bearing (degrees)": v["wind_bearing"],
        "Visibility (km)": v["visibility"],
        "Pressure (millibars)": v["pressure"],
        "Month": int(v["month"]),
        "Hour": int(v["hour"]),
    }
    df = pd.DataFrame([row])

    # one-hot columns: start at 0 for all features, then switch on the chosen ones
    df = df.reindex(columns=FEATURE_COLUMNS, fill_value=0)
    df[f"Summary_{v['summary']}"] = 1
    df[f"Precip Type_{v['precip']}"] = 1

    # same feature order as training, then the same scaler
    scaled = scaler.transform(df[FEATURE_COLUMNS])
    return float(model.predict(scaled, verbose=0)[0][0])


@app.route("/")
def home():
    return render_template("index.html")


@app.route("/predict", methods=["GET", "POST"])
def predict():
    if request.method == "GET":
        return render_template(
            "predict.html", fields=NUMERIC_FIELDS, summaries=SUMMARY_OPTIONS,
            precips=PRECIP_OPTIONS, errors=[], form={},
        )

    values, errors = validate(request.form)
    if errors:
        return render_template(
            "predict.html", fields=NUMERIC_FIELDS, summaries=SUMMARY_OPTIONS,
            precips=PRECIP_OPTIONS, errors=errors, form=request.form,
        )

    result = predict_temperature(values)
    return render_template("result.html", result=round(result, 1), values=values)


if __name__ == "__main__":
    port = int(os.environ.get("PORT", 7860))
    app.run(host="0.0.0.0", port=port, debug=False)