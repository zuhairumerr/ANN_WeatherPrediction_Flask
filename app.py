import os
import json

import numpy as np
from flask import Flask, render_template, request

app = Flask(__name__)

BASE_DIR = os.path.dirname(os.path.abspath(__file__))
MODEL_DIR = os.path.join(BASE_DIR, "model")

# load the saved ANN weights and the scaler values once, when the app starts
# (weights.npz and scaler.json were exported from the trained Keras model and scaler)
weights = np.load(os.path.join(MODEL_DIR, "weights.npz"))
ACTIVATIONS = [str(a) for a in weights["activations"]]
LAYERS = [(weights[f"w{i}"], weights[f"b{i}"]) for i in range(len(ACTIVATIONS))]

with open(os.path.join(MODEL_DIR, "scaler.json")) as f:
    scaler_values = json.load(f)
SCALER_MEAN = np.array(scaler_values["mean"])
SCALER_SCALE = np.array(scaler_values["scale"])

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


def run_ann(x):
    """Forward pass through the saved ANN (same maths as Keras Dense layers)."""
    for (w, b), act in zip(LAYERS, ACTIVATIONS):
        x = x @ w + b
        if act == "relu":
            x = np.maximum(0, x)
        elif act == "tanh":
            x = np.tanh(x)
        elif act == "sigmoid":
            x = 1 / (1 + np.exp(-x))
        # "linear" (the output layer) needs nothing
    return x


def predict_temperature(v):
    """Build the row exactly like in training, scale it, and run the ANN."""
    # start with zeros for every training column, in the training order
    row = np.zeros(len(FEATURE_COLUMNS))
    position = {name: i for i, name in enumerate(FEATURE_COLUMNS)}

    row[position["Humidity"]] = v["humidity"]
    row[position["Wind Speed (km/h)"]] = v["wind_speed"]
    row[position["Wind Bearing (degrees)"]] = v["wind_bearing"]
    row[position["Visibility (km)"]] = v["visibility"]
    row[position["Pressure (millibars)"]] = v["pressure"]
    row[position["Month"]] = int(v["month"])
    row[position["Hour"]] = int(v["hour"])

    # one-hot columns: switch on the chosen categories
    row[position[f"Summary_{v['summary']}"]] = 1
    row[position[f"Precip Type_{v['precip']}"]] = 1

    # same scaling as StandardScaler: (x - mean) / scale
    scaled = (row - SCALER_MEAN) / SCALER_SCALE
    return float(run_ann(scaled.reshape(1, -1))[0][0])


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