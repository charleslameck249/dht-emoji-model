from flask import Flask, request, jsonify
import pickle
import pandas as pd

app = Flask(__name__)

with open("dht_temperature_emoji_model.pkl", "rb") as f:
    model = pickle.load(f)

@app.route("/")
def home():
    return "DHT Emoji Model is running"

@app.route("/predict", methods=["POST"])
def predict():
    data = request.get_json()

    temperature = data["temperature"]
    humidity = data["humidity"]

    X = pd.DataFrame({
        "Temperature": [temperature],
        "Humidity": [humidity]
    })

    prediction = model.predict(X)[0]

    return jsonify({
        "emoji": str(prediction)
    })
