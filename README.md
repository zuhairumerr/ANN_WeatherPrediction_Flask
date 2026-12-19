---
title: Temperature Predictor ANN
emoji: 🌡️
colorFrom: blue
colorTo: indigo
sdk: docker
app_port: 7860
---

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
├── requirements.txt    Python dependencies
├── Dockerfile          used for the Hugging Face Docker Space
├── model/
│   ├── ann_model.keras saved ANN
│   ├── scaler.pkl      saved StandardScaler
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

## How to use the app

1. Open the home page and click **Try it**.
2. Fill in the weather readings and choose a summary and precipitation type.
3. Click **Predict temperature**. The predicted temperature is shown on the result page.
4. If something is empty or outside the allowed range, the form shows an error message.

## How the prediction works

1. Flask receives the form data at `/predict`.
2. The input is validated (not empty, numeric, inside a sensible range, valid dropdown choice).
3. The values are arranged into one row with the same columns, in the same order, as in training.
4. The saved scaler transforms the row.
5. The saved ANN predicts the temperature, which is displayed on the result page.

## Deployment

The app is deployed as a Docker Space on Hugging Face (see `Dockerfile`; it serves the app with gunicorn on port 7860).

## Acknowledgements

- Dataset: Weather in Szeged 2006-2016 on Kaggle.
- Flask, TensorFlow/Keras and scikit-learn documentation.