# Temperature Predictor (ANN + Flask)

A small web app that predicts the temperature (in degrees Celsius) from weather readings
using an Artificial Neural Network.

## About the project

- **Dataset:** Weather in Szeged 2006-2016, hourly records (`weatherHistory.csv`), from Kaggle:
  https://www.kaggle.com/datasets/muthuj7/weather-dataset
  (check the dataset page for its license and attribution)
- **Problem type:** regression
- **Target:** `Temperature (C)`
- **Model:** Keras ANN with two hidden layers (32 and 16 neurons, ReLU activation) and one linear output neuron,
  trained with the Adam optimizer and MSE loss. The model was trained in Lab Task 4 and saved for this app.
- **Test results:** RMSE about 3.06 C, R2 about 0.90

### Inputs the user enters

Humidity, wind speed, wind bearing, visibility, pressure, month, hour of day,
weather summary (dropdown) and precipitation type (dropdown).

### Preprocessing (same as training)

- Month and hour are taken from the date.
- `Apparent Temperature (C)` is not used because it almost gives away the target (data leakage).
- `Summary` and `Precip Type` are one-hot encoded.
- Features are standardised with a `StandardScaler` fitted on the training data only.

## Project structure

```
ann-weather-flask/
├── app.py              Flask application
├── export_weights.py   exports the Keras model and scaler to NumPy/JSON files
├── requirements.txt    Python dependencies
├── model/
│   ├── ann_model.keras saved Keras ANN
│   ├── scaler.pkl      saved StandardScaler
│   ├── weights.npz     the ANN weights used by the app
│   ├── scaler.json     the scaler mean and scale used by the app
│   └── meta.json       feature order and dropdown options
├── templates/          HTML pages (home, form, result)
└── static/style.css    styling
```

## How to run it locally

1. Install Python 3.10 or newer.
2. Clone the repo and install the dependencies:
   ```
   git clone <your-repo-url>
   cd ann-weather-flask
   pip install -r requirements.txt
   ```
3. Start the app:
   ```
   python app.py
   ```
4. Open http://localhost:7860 in your browser.

The files in `model/` are already included. `export_weights.py` is only needed if you retrain the
model (it needs TensorFlow installed) and want to regenerate `weights.npz` and `scaler.json`.

## How to use the app

1. Open the home page and click **Try it**.
2. Fill in the weather readings and choose a summary and precipitation type.
3. Click **Predict temperature**. The predicted temperature is shown on the result page.
4. If something is empty or outside the allowed range, the form shows an error message.

## How the prediction works

1. Flask receives the form data at `/predict`.
2. The input is validated (not empty, numeric, inside a sensible range, valid dropdown choice).
3. The values are arranged into one row with the same columns, in the same order, as in training.
4. The saved scaler values (mean and scale) standardise the row.
5. The saved ANN weights are applied layer by layer, and the predicted temperature is shown on the result page.

## Deployment

The app is deployed on Render as a free Python web service
(build command: `pip install -r requirements.txt`, start command: `gunicorn app:app`).
The trained Keras model was exported to NumPy files (`export_weights.py`), so the deployed app
does not need TensorFlow. The NumPy version gives the same predictions as the Keras model.

## Acknowledgements

- Dataset: Weather in Szeged 2006-2016 on Kaggle.
- Flask, TensorFlow/Keras and scikit-learn documentation.