from flask import Flask, render_template, request
import pickle
import pandas as pd

app = Flask(__name__)

# Load AI Model
with open("model/traffic_model.pkl", "rb") as file:
    model = pickle.load(file)


@app.route("/")
def home():
    return render_template("index.html")


@app.route("/predict", methods=["POST"])
def predict():

    hour = int(request.form["hour"])
    day = int(request.form["day"])
    vehicle_count = int(request.form["vehicle_count"])
    average_speed = float(request.form["average_speed"])

    input_data = pd.DataFrame(
        [[hour, day, vehicle_count, average_speed]],
        columns=[
            "hour",
            "day",
            "vehicle_count",
            "average_speed"
        ]
    )

    prediction = model.predict(input_data)[0]

    if prediction == "High":
        message = "Heavy Traffic! Avoid this route if possible."

    elif prediction == "Medium":
        message = "Moderate Traffic. Travel carefully."

    else:
        message = "Low Traffic. Road is clear."

    return render_template(
        "index.html",
        prediction=prediction,
        message=message
    )


if __name__ == "__main__":
    app.run(debug=True)