"""Generate the dataset, preprocess, train/test the model, save it with joblib.
Run:  python train_model.py
"""
import json
import os

import joblib
import numpy as np
import pandas as pd
from sklearn.ensemble import RandomForestRegressor
from sklearn.linear_model import LinearRegression
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score
from sklearn.model_selection import cross_val_score, train_test_split

BASE = os.path.dirname(os.path.abspath(__file__))
DATASET_PATH = os.path.join(BASE, "dataset", "student_dataset.csv")
MODEL_PATH = os.path.join(BASE, "models", "model.pkl")
METRICS_PATH = os.path.join(BASE, "models", "metrics.json")
FEATURES = ["attendance", "internal_marks", "assignment_score", "previous_result"]
TARGET = "final_score"


def classify(score):
    if score >= 80:
        return "Excellent"
    if score >= 65:
        return "Good"
    if score >= 50:
        return "Average"
    return "Poor"


def generate_dataset(n=600, seed=42):
    """Synthetic sample dataset (replace with real college data if available)."""
    rng = np.random.default_rng(seed)
    ability = np.clip(rng.normal(65, 16, n), 20, 98)

    def feat(noise, shift=0.0, lo=0, hi=100):
        return np.clip(ability + shift + rng.normal(0, noise, n), lo, hi).round(1)

    df = pd.DataFrame({
        "attendance": feat(10, 8, 30, 100),
        "internal_marks": feat(9),
        "assignment_score": feat(8, 5),
        "previous_result": feat(7),
    })
    final = (0.10 * df.attendance + 0.30 * df.internal_marks
             + 0.20 * df.assignment_score + 0.40 * df.previous_result
             + rng.normal(0, 2.5, n))
    df[TARGET] = np.clip(final, 0, 100).round(1)
    return df


def main():
    os.makedirs(os.path.dirname(MODEL_PATH), exist_ok=True)
    df = generate_dataset()
    df.to_csv(DATASET_PATH, index=False)

    # Preprocessing: drop missing/duplicate rows, keep values in valid 0-100 range
    df = df.dropna().drop_duplicates()
    df[FEATURES + [TARGET]] = df[FEATURES + [TARGET]].clip(0, 100)

    X, y = df[FEATURES], df[TARGET]
    X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)

    lr = LinearRegression().fit(X_train, y_train)
    rf = RandomForestRegressor(n_estimators=300, max_depth=12, random_state=42, n_jobs=-1)
    rf.fit(X_train, y_train)

    pred = rf.predict(X_test)
    cat_acc = float(np.mean([classify(a) == classify(b) for a, b in zip(y_test, pred)]))
    metrics = {
        "algorithm": "Random Forest Regressor",
        "train_rows": int(len(X_train)),
        "test_rows": int(len(X_test)),
        "r2": round(float(r2_score(y_test, pred)), 4),
        "mae": round(float(mean_absolute_error(y_test, pred)), 3),
        "rmse": round(float(np.sqrt(mean_squared_error(y_test, pred))), 3),
        "category_accuracy": round(cat_acc * 100, 2),
        "cv_r2_mean": round(float(cross_val_score(rf, X, y, cv=5, scoring="r2").mean()), 4),
        "linear_regression_r2": round(float(r2_score(y_test, lr.predict(X_test))), 4),
        "feature_importance": {f: round(float(i), 4) for f, i in zip(FEATURES, rf.feature_importances_)},
    }
    joblib.dump(rf, MODEL_PATH)
    with open(METRICS_PATH, "w") as fh:
        json.dump(metrics, fh, indent=2)
    print("Model saved to", MODEL_PATH)
    print(json.dumps(metrics, indent=2))


if __name__ == "__main__":
    main()
