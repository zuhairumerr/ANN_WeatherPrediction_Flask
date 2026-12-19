# Run this once on your computer (it needs TensorFlow).
# It reads the saved Keras model and scaler and writes plain numpy/json files,
# so the web app can run without TensorFlow.
import json
import joblib
import numpy as np
from tensorflow import keras

model = keras.models.load_model("model/ann_model.keras")
scaler = joblib.load("model/scaler.pkl")

arrays = {}
activations = []
dense_layers = [l for l in model.layers if l.__class__.__name__ == "Dense"]

for i, layer in enumerate(dense_layers):
    w, b = layer.get_weights()
    arrays[f"w{i}"] = w
    arrays[f"b{i}"] = b
    activations.append(layer.get_config()["activation"])

arrays["activations"] = np.array(activations)
np.savez("model/weights.npz", **arrays)

with open("model/scaler.json", "w") as f:
    json.dump({"mean": scaler.mean_.tolist(), "scale": scaler.scale_.tolist()}, f)

print("layers:", len(dense_layers), "activations:", activations)
print("saved model/weights.npz and model/scaler.json")