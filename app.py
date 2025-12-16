import os
import json
import joblib
import numpy as np
import pandas as pd
from flask import Flask, render_template, request

MODEL_PATH = os.path.join("model", "best_model.joblib")
FEATURES_PATH = os.path.join("model", "feature_names.json")
BEST_NAME_PATH = os.path.join("model", "best_model_name.txt")

app = Flask(__name__)

def load_artifacts():
    if not os.path.exists(MODEL_PATH) or not os.path.exists(FEATURES_PATH):
        raise FileNotFoundError("Model bulunamadı. Önce `python train_model.py` çalıştır.")
    model = joblib.load(MODEL_PATH)
    with open(FEATURES_PATH, "r", encoding="utf-8") as f:
        feature_names = json.load(f)
    best_name = None
    if os.path.exists(BEST_NAME_PATH):
        with open(BEST_NAME_PATH, "r", encoding="utf-8") as f:
            best_name = f.read().strip()
    return model, feature_names, best_name

model, feature_names, best_name = load_artifacts()

@app.get("/")
def index():
    return render_template("index.html", features=feature_names, best_name=best_name)

@app.post("/predict")
def predict():
    values = {}
    for feat in feature_names:
        raw = request.form.get(feat, "").strip()
        if raw == "":
            return render_template("result.html", ok=False, message=f"Boş alan: {feat}")
        try:
            values[feat] = float(raw)
        except ValueError:
            return render_template("result.html", ok=False, message=f"{feat} sayısal olmalı. Girilen: {raw}")

    X = pd.DataFrame([values], columns=feature_names)

    pred = int(model.predict(X)[0])

    confidence = None
    try:
        proba = model.predict_proba(X)[0]
        confidence = float(np.max(proba))
    except Exception:
        # bazı modellerde proba yoksa sorun değil
        pass

    label = "Parkinson (1)" if pred == 1 else "Sağlıklı (0)"

    return render_template(
        "result.html",
        ok=True,
        label=label,
        prediction=pred,
        confidence=confidence,
        best_name=best_name
    )

if __name__ == "__main__":
    app.run(debug=True)
