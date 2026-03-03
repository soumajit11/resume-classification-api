import pickle
from flask import Flask, request, jsonify
from preprocess import clean_text

app = Flask(__name__)

# Load model and vectorizer
with open("model/model.pkl", "rb") as f:
    model = pickle.load(f)

with open("model/vectorizer.pkl", "rb") as f:
    vectorizer = pickle.load(f)

@app.route("/")
def home():
    return "Resume Classification API is Running!"

@app.route("/predict", methods=["POST"])
def predict():
    data = request.get_json()
    
    if "resume_text" not in data:
        return jsonify({"error": "Please provide resume_text"}), 400

    cleaned = clean_text(data["resume_text"])
    vectorized = vectorizer.transform([cleaned])
    prediction = model.predict(vectorized)[0]

    return jsonify({"predicted_category": prediction})

if __name__ == "__main__":
    app.run(debug=True)