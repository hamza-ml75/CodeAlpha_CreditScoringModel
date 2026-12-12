"""Train, compare and evaluate credit scoring models."""
import json
from pathlib import Path

import joblib
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import pandas as pd
from sklearn.ensemble import RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (ConfusionMatrixDisplay, RocCurveDisplay, accuracy_score,
                             f1_score, precision_score, recall_score, roc_auc_score)
from sklearn.model_selection import train_test_split
from sklearn.pipeline import Pipeline
from sklearn.tree import DecisionTreeClassifier

from src.data_generator import TARGET
from src.features import add_features, build_preprocessor


def get_models(seed: int = 42) -> dict:
    return {
        "Logistic Regression": LogisticRegression(max_iter=1000, class_weight="balanced"),
        "Decision Tree": DecisionTreeClassifier(max_depth=6, min_samples_leaf=20,
                                                class_weight="balanced", random_state=seed),
        "Random Forest": RandomForestClassifier(n_estimators=200, min_samples_leaf=5,
                                                class_weight="balanced", n_jobs=-1,
                                                random_state=seed),
    }


def evaluate(y_true, y_pred, y_prob) -> dict:
    return {
        "accuracy": accuracy_score(y_true, y_pred),
        "precision": precision_score(y_true, y_pred, zero_division=0),
        "recall": recall_score(y_true, y_pred, zero_division=0),
        "f1": f1_score(y_true, y_pred, zero_division=0),
        "roc_auc": roc_auc_score(y_true, y_prob),
    }


def run_training(df: pd.DataFrame, out_dir: str = ".", seed: int = 42, test_size: float = 0.2):
    out = Path(out_dir)
    (out / "models").mkdir(parents=True, exist_ok=True)
    (out / "reports").mkdir(parents=True, exist_ok=True)

    df = add_features(df)
    X, y = df.drop(columns=[TARGET]), df[TARGET]
    X_tr, X_te, y_tr, y_te = train_test_split(X, y, test_size=test_size,
                                              stratify=y, random_state=seed)
    results, fitted = {}, {}
    for name, model in get_models(seed).items():
        pipe = Pipeline([("prep", build_preprocessor(X_tr)), ("model", model)])
        pipe.fit(X_tr, y_tr)
        pred = pipe.predict(X_te)
        prob = pipe.predict_proba(X_te)[:, 1]
        results[name] = evaluate(y_te, pred, prob)
        fitted[name] = (pipe, pred, prob)

    best = max(results, key=lambda k: results[k]["roc_auc"])
    best_pipe, best_pred, best_prob = fitted[best]
    joblib.dump(best_pipe, out / "models" / "credit_model.joblib")

    summary = pd.DataFrame(results).T.round(4)
    summary.to_csv(out / "reports" / "model_comparison.csv")
    (out / "reports" / "metrics.json").write_text(
        json.dumps({"best_model": best, "metrics": results[best]}, indent=2))

    # Plots
    fig, ax = plt.subplots(figsize=(6, 5))
    for name, (_, _, prob) in fitted.items():
        RocCurveDisplay.from_predictions(y_te, prob, name=name, ax=ax)
    ax.plot([0, 1], [0, 1], "k--", alpha=0.4)
    ax.set_title("ROC Curves")
    fig.savefig(out / "reports" / "roc_curves.png", dpi=120, bbox_inches="tight")
    plt.close(fig)

    fig, ax = plt.subplots(figsize=(5, 4))
    ConfusionMatrixDisplay.from_predictions(y_te, best_pred, ax=ax, cmap="Blues")
    ax.set_title(f"Confusion Matrix - {best}")
    fig.savefig(out / "reports" / "confusion_matrix.png", dpi=120, bbox_inches="tight")
    plt.close(fig)

    return best, summary, best_pipe
