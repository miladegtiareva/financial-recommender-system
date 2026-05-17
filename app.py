from flask import Flask, request, render_template, jsonify
import pandas as pd
import pickle
import shap
import numpy as np

# -------------------------
# Загружаем модель и трансформер
# -------------------------
with open("model.pkl", "rb") as f:
    clf = pickle.load(f)

with open("preprocessor.pkl", "rb") as f:
    preprocessor = pickle.load(f)

app = Flask(__name__)

@app.route("/")
def home():
    return render_template("index.html")

@app.route("/recommend", methods=["POST"])
def recommend():
    user_data = request.json

    # Поддержка одного или нескольких входов
    if isinstance(user_data, dict):
        user_data = [user_data]

    df = pd.DataFrame(user_data)

    # Предобработка
    X_processed = preprocessor.transform(df)

    # Предсказания
    probs = clf.predict_proba(X_processed)
    classes = clf.classes_

    recommendations_list = []
    shap_list = []

    # SHAP объяснение
    explainer = shap.TreeExplainer(clf)
    shap_values = explainer.shap_values(X_processed)

    feature_names = preprocessor.get_feature_names_out()

    for i in range(len(df)):

        # --- рекомендации ---
        recs = {
            cls: round(float(probs[i][j]), 3)
            for j, cls in enumerate(classes)
        }
        recommendations_list.append(recs)

        shap_contrib = {}

        # ====== ВАЖНО ======
        # Обработка разных форматов SHAP
        if isinstance(shap_values, list):
            # старый формат (multiclass)
            for class_idx, cls in enumerate(classes):
                values = shap_values[class_idx][i]
                shap_contrib[cls] = {
                    feature: round(float(values[j]), 3)
                    for j, feature in enumerate(feature_names)
                }

        elif isinstance(shap_values, np.ndarray):
            # новый формат (n_samples, n_features) или (n_samples, n_features, n_classes)

            if shap_values.ndim == 3:
                # multiclass новый формат
                for class_idx, cls in enumerate(classes):
                    values = shap_values[i, :, class_idx]
                    shap_contrib[cls] = {
                        feature: round(float(values[j]), 3)
                        for j, feature in enumerate(feature_names)
                    }

            else:
                # binary
                values = shap_values[i]
                shap_contrib[classes[1]] = {
                    feature: round(float(values[j]), 3)
                    for j, feature in enumerate(feature_names)
                }

        shap_list.append(shap_contrib)

    return jsonify({
        "recommendations": recommendations_list,
        "shap": shap_list
    })


if __name__ == "__main__":
    app.run(debug=True)