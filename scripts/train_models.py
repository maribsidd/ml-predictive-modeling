"""
=============================================================
  Predictive Modeling Using Machine Learning
  Script 2: train_models.py
  Purpose : Train Linear Regression, Decision Tree,
            and Random Forest — compare all three
=============================================================
"""

import pickle, os
import numpy as np
import pandas as pd
from sklearn.linear_model import LogisticRegression
from sklearn.tree import DecisionTreeClassifier
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import (accuracy_score, classification_report,
                              confusion_matrix, roc_auc_score)

def load_data():
    with open("models/preprocessed_data.pkl", "rb") as f:
        return pickle.load(f)

def train_and_evaluate(name, model, X_train, X_test, y_train, y_test):
    print(f"\n{'─'*55}")
    print(f"  🤖  {name}")
    print(f"{'─'*55}")

    model.fit(X_train, y_train)
    y_pred  = model.predict(X_test)
    y_proba = model.predict_proba(X_test)[:, 1]

    acc     = accuracy_score(y_test, y_pred)
    roc_auc = roc_auc_score(y_test, y_proba)
    cm      = confusion_matrix(y_test, y_pred)

    print(f"  Accuracy  : {acc*100:.2f}%")
    print(f"  ROC-AUC   : {roc_auc:.4f}")
    print(f"\n  Confusion Matrix:\n  {cm}")
    print(f"\n  Classification Report:\n")
    print(classification_report(y_test, y_pred,
          target_names=["Stayed (0)", "Left (1)"]))

    return model, y_pred, y_proba, acc, roc_auc, cm

def train_all():
    print("=" * 55)
    print("  STEP 2: Training & Evaluating Models")
    print("=" * 55)

    X_train, X_test, y_train, y_test, feature_names, *_ = load_data()

    models = {
        "Logistic Regression": LogisticRegression(max_iter=1000, random_state=42),
        "Decision Tree":       DecisionTreeClassifier(max_depth=5, random_state=42),
        "Random Forest":       RandomForestClassifier(n_estimators=100, random_state=42),
    }

    results = {}
    trained = {}
    for name, mdl in models.items():
        mdl, y_pred, y_proba, acc, auc, cm = train_and_evaluate(
            name, mdl, X_train, X_test, y_train, y_test
        )
        results[name] = {"acc": acc, "auc": auc, "cm": cm,
                         "y_pred": y_pred, "y_proba": y_proba}
        trained[name] = mdl

    # ── Summary Table ─────────────────────────────────────────
    print("\n" + "=" * 55)
    print("  📊 MODEL COMPARISON SUMMARY")
    print("=" * 55)
    print(f"  {'Model':<25} {'Accuracy':>10} {'ROC-AUC':>10}")
    print(f"  {'─'*45}")
    best_name, best_acc = "", 0
    for name, r in results.items():
        tag = " ⭐" if r["acc"] > best_acc else ""
        print(f"  {name:<25} {r['acc']*100:>9.2f}% {r['auc']:>10.4f}{tag}")
        if r["acc"] > best_acc:
            best_acc, best_name = r["acc"], name
    print(f"\n  🏆 Best Model: {best_name} ({best_acc*100:.2f}% accuracy)\n")

    # ── Save everything ───────────────────────────────────────
    with open("models/trained_models.pkl", "wb") as f:
        pickle.dump((trained, results, feature_names,
                     X_test, y_test), f)
    print("💾 Saved trained models → models/trained_models.pkl")
    print("✅ Training Complete!\n")

if __name__ == "__main__":
    train_all()
