from pathlib import Path
import json
import joblib
import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.compose import ColumnTransformer
from sklearn.pipeline import Pipeline
from sklearn.impute import SimpleImputer
from sklearn.preprocessing import StandardScaler
from sklearn.linear_model import LogisticRegression
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import accuracy_score, precision_score, recall_score, f1_score, roc_auc_score, confusion_matrix, classification_report

ROOT = Path(__file__).resolve().parents[1]
DATA = ROOT / "data" / "diabetes.csv"
MODEL_DIR = ROOT / "models"
REPORT_DIR = ROOT / "reports"
MODEL_DIR.mkdir(exist_ok=True)
REPORT_DIR.mkdir(exist_ok=True)

FEATURES = [
    "Pregnancies", "Glucose", "BloodPressure", "SkinThickness", "Insulin",
    "BMI", "DiabetesPedigreeFunction", "Age"
]
TARGET = "Outcome"
ZERO_AS_MISSING = ["Glucose", "BloodPressure", "SkinThickness", "Insulin", "BMI"]

def main():
    if not DATA.exists():
        raise FileNotFoundError("Dataset missing. Run: python src/download_data.py")

    df = pd.read_csv(DATA, na_values=["NA", "N/A", ""])

    df = df.apply(pd.to_numeric, errors="coerce")
    X = df[FEATURES].copy()
    y = df[TARGET].astype(int)

    # In this dataset, zero for several clinical measurements can represent missing/unrecorded values.
    X[ZERO_AS_MISSING] = X[ZERO_AS_MISSING].replace(0, float("nan"))

    def create_preprocessor():
        return ColumnTransformer([
            ("numeric", Pipeline([
                ("imputer", SimpleImputer(strategy="median")),
                ("scaler", StandardScaler())
            ]), FEATURES)
        ])

    models = {
        "logistic_regression": LogisticRegression(max_iter=2000, class_weight="balanced"),
        "random_forest": RandomForestClassifier(
            n_estimators=350, max_depth=None, min_samples_leaf=2,
            class_weight="balanced", random_state=42
        )
    }

    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.2, random_state=42, stratify=y
    )

    results = {}
    best_name, best_pipeline, best_f1 = None, None, -1
    for name, estimator in models.items():
        pipe = Pipeline([
            ("preprocess", create_preprocessor()),
            ("model", estimator)
        ])
        pipe.fit(X_train, y_train)
        pred = pipe.predict(X_test)
        prob = pipe.predict_proba(X_test)[:, 1]
        metrics = {
            "accuracy": float(accuracy_score(y_test, pred)),
            "precision": float(precision_score(y_test, pred, zero_division=0)),
            "recall": float(recall_score(y_test, pred, zero_division=0)),
            "f1": float(f1_score(y_test, pred, zero_division=0)),
            "roc_auc": float(roc_auc_score(y_test, prob)),
            "confusion_matrix": confusion_matrix(y_test, pred).tolist(),
            "classification_report": classification_report(y_test, pred, zero_division=0, output_dict=True)
        }
        results[name] = metrics
        if metrics["f1"] > best_f1:
            best_name, best_pipeline, best_f1 = name, pipe, metrics["f1"]

    joblib.dump(best_pipeline, MODEL_DIR / "diabetes_pipeline.joblib")
    with open(REPORT_DIR / "metrics.json", "w") as f:
        json.dump({"selected_model": best_name, "models": results}, f, indent=2)
    print("Model comparison:")
    for name, m in results.items():
        print(f"{name}: F1={m['f1']:.3f}, Recall={m['recall']:.3f}, ROC-AUC={m['roc_auc']:.3f}")
    print(f"Saved selected model ({best_name}) to models/diabetes_pipeline.joblib")
    print("Metrics saved to reports/metrics.json")

if __name__ == "__main__":
    main()
