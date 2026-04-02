from flask import Flask, render_template, request
import pickle
import numpy as np

app = Flask(__name__)

# Load model
model = pickle.load(open("model/model.pkl", "rb"))

@app.route("/")
def home():
    return render_template("index.html")

@app.route("/predict", methods=["POST"])
def predict():
    area = float(request.form["area"])
    bedrooms = int(request.form["bedrooms"])
    age = int(request.form["age"])
    location = int(request.form["location"])

    features = np.array([[area, bedrooms, age, location]])
    prediction = model.predict(features)[0]

    return render_template("index.html", prediction_text=f"Estimated Price: ₹ {int(prediction)}")

if __name__ == "__main__":
    app.run(debug=True)