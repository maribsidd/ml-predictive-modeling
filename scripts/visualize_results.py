"""
=============================================================
  Predictive Modeling Using Machine Learning
  Script 3: visualize_results.py
  Purpose : Confusion matrices, ROC curves, feature importance
=============================================================
"""

import pickle, os
import numpy as np
import matplotlib.pyplot as plt
import matplotlib.gridspec as gridspec
import seaborn as sns
from sklearn.metrics import roc_curve, auc, ConfusionMatrixDisplay

sns.set_theme(style="whitegrid")
plt.rcParams["figure.dpi"] = 120
os.makedirs("outputs", exist_ok=True)

def load_models():
    with open("models/trained_models.pkl", "rb") as f:
        return pickle.load(f)

# ── CHART 1: Confusion Matrices (3 side-by-side) ─────────────
def plot_confusion_matrices(trained, results, y_test):
    print("📊 Chart 1: Confusion Matrices")
    fig, axes = plt.subplots(1, 3, figsize=(15, 4))
    fig.suptitle("Confusion Matrices — All Models", fontsize=16, fontweight="bold", y=1.02)

    colors = ["Blues", "Greens", "Oranges"]
    for ax, (name, r), cmap in zip(axes, results.items(), colors):
        cm = r["cm"]
        disp = ConfusionMatrixDisplay(confusion_matrix=cm,
                                      display_labels=["Stayed", "Left"])
        disp.plot(ax=ax, colorbar=False, cmap=cmap)
        ax.set_title(f"{name}\nAccuracy: {r['acc']*100:.1f}%", fontsize=12, fontweight="bold")

    plt.tight_layout()
    plt.savefig("outputs/chart1_confusion_matrices.png", bbox_inches="tight")
    plt.close()
    print("   ✅ Saved → outputs/chart1_confusion_matrices.png\n")

# ── CHART 2: ROC Curves ───────────────────────────────────────
def plot_roc_curves(results, y_test):
    print("📊 Chart 2: ROC Curves")
    fig, ax = plt.subplots(figsize=(8, 6))
    colors = ["#2196F3", "#4CAF50", "#FF5722"]
    styles = ["-", "--", "-."]

    for (name, r), color, ls in zip(results.items(), colors, styles):
        fpr, tpr, _ = roc_curve(y_test, r["y_proba"])
        roc_auc = auc(fpr, tpr)
        ax.plot(fpr, tpr, color=color, lw=2.5, linestyle=ls,
                label=f"{name} (AUC = {roc_auc:.3f})")

    ax.plot([0, 1], [0, 1], "k--", lw=1.5, label="Random Classifier (AUC = 0.500)")
    ax.fill_between([0, 1], [0, 1], alpha=0.05, color="gray")
    ax.set_xlim([0.0, 1.0])
    ax.set_ylim([0.0, 1.05])
    ax.set_xlabel("False Positive Rate", fontsize=13)
    ax.set_ylabel("True Positive Rate", fontsize=13)
    ax.set_title("ROC Curves — Model Comparison", fontsize=15, fontweight="bold")
    ax.legend(loc="lower right", fontsize=11)
    plt.tight_layout()
    plt.savefig("outputs/chart2_roc_curves.png")
    plt.close()
    print("   ✅ Saved → outputs/chart2_roc_curves.png\n")

# ── CHART 3: Feature Importance (Random Forest) ──────────────
def plot_feature_importance(trained, feature_names):
    print("📊 Chart 3: Feature Importance (Random Forest)")
    rf = trained["Random Forest"]
    importances = rf.feature_importances_
    indices = np.argsort(importances)[::-1]
    sorted_features = [feature_names[i] for i in indices]
    sorted_imp = importances[indices]

    fig, ax = plt.subplots(figsize=(9, 6))
    colors = plt.cm.RdYlGn(np.linspace(0.3, 0.9, len(sorted_features)))[::-1]
    bars = ax.barh(sorted_features[::-1], sorted_imp[::-1],
                   color=colors[::-1], edgecolor="white")
    for bar, val in zip(bars, sorted_imp[::-1]):
        ax.text(bar.get_width() + 0.002, bar.get_y() + bar.get_height() / 2,
                f"{val:.3f}", va="center", fontsize=10)
    ax.set_xlabel("Feature Importance Score", fontsize=12)
    ax.set_title("Feature Importance — Random Forest", fontsize=15, fontweight="bold")
    ax.set_xlim(0, max(sorted_imp) + 0.05)
    plt.tight_layout()
    plt.savefig("outputs/chart3_feature_importance.png")
    plt.close()
    print("   ✅ Saved → outputs/chart3_feature_importance.png\n")

# ── CHART 4: Model Accuracy & AUC Comparison Bar ─────────────
def plot_model_comparison(results):
    print("📊 Chart 4: Model Comparison Bar Chart")
    names = list(results.keys())
    accs  = [r["acc"] * 100 for r in results.values()]
    aucs  = [r["auc"] * 100 for r in results.values()]

    x = np.arange(len(names))
    width = 0.35
    fig, ax = plt.subplots(figsize=(9, 5))
    b1 = ax.bar(x - width/2, accs, width, label="Accuracy (%)",
                color="#2196F3", edgecolor="white", linewidth=0.8)
    b2 = ax.bar(x + width/2, aucs, width, label="ROC-AUC (%)",
                color="#FF5722", edgecolor="white", linewidth=0.8)

    for bar in list(b1) + list(b2):
        ax.text(bar.get_x() + bar.get_width() / 2, bar.get_height() + 0.5,
                f"{bar.get_height():.1f}%", ha="center", va="bottom", fontsize=10, fontweight="bold")

    ax.set_xticks(x)
    ax.set_xticklabels(names, fontsize=11)
    ax.set_ylabel("Score (%)", fontsize=12)
    ax.set_ylim(0, 115)
    ax.set_title("Model Performance Comparison", fontsize=15, fontweight="bold")
    ax.legend(fontsize=11)
    plt.tight_layout()
    plt.savefig("outputs/chart4_model_comparison.png")
    plt.close()
    print("   ✅ Saved → outputs/chart4_model_comparison.png\n")

# ── CHART 5: Decision Tree Depth vs Accuracy ─────────────────
def plot_decision_tree_depth(X_train, X_test, y_train, y_test):
    print("📊 Chart 5: Decision Tree — Depth vs Accuracy")
    from sklearn.tree import DecisionTreeClassifier
    from sklearn.metrics import accuracy_score

    depths = range(1, 16)
    train_accs, test_accs = [], []
    for d in depths:
        dt = DecisionTreeClassifier(max_depth=d, random_state=42)
        dt.fit(X_train, y_train)
        train_accs.append(accuracy_score(y_train, dt.predict(X_train)))
        test_accs.append(accuracy_score(y_test, dt.predict(X_test)))

    fig, ax = plt.subplots(figsize=(9, 5))
    ax.plot(depths, [a*100 for a in train_accs], "b-o", label="Train Accuracy", linewidth=2)
    ax.plot(depths, [a*100 for a in test_accs],  "r-s", label="Test Accuracy",  linewidth=2)
    best_depth = list(depths)[test_accs.index(max(test_accs))]
    ax.axvline(best_depth, color="green", linestyle="--", alpha=0.7,
               label=f"Best Depth = {best_depth}")
    ax.set_xlabel("Tree Depth", fontsize=12)
    ax.set_ylabel("Accuracy (%)", fontsize=12)
    ax.set_title("Decision Tree: Depth vs Accuracy (Overfitting Check)",
                 fontsize=14, fontweight="bold")
    ax.legend(fontsize=11)
    ax.set_xticks(list(depths))
    plt.tight_layout()
    plt.savefig("outputs/chart5_dt_depth_vs_accuracy.png")
    plt.close()
    print("   ✅ Saved → outputs/chart5_dt_depth_vs_accuracy.png\n")

# ── RUN ALL ───────────────────────────────────────────────────
def visualize():
    print("=" * 55)
    print("  STEP 3: Generating Visualizations")
    print("=" * 55)

    trained, results, feature_names, X_test, y_test = load_models()

    with open("models/preprocessed_data.pkl", "rb") as f:
        X_train_s, X_test_s, y_train, y_test_s, _, scaler = f.read(), *[None]*5
    import pickle as _p
    with open("models/preprocessed_data.pkl", "rb") as f:
        X_train_s, X_test_s, y_train_s, y_test_s, _, scaler = _p.load(f)

    plot_confusion_matrices(trained, results, y_test)
    plot_roc_curves(results, y_test)
    plot_feature_importance(trained, feature_names)
    plot_model_comparison(results)
    plot_decision_tree_depth(X_train_s, X_test_s, y_train_s, y_test_s)

    print("=" * 55)
    print("  ✅ All 5 Visualizations Generated!")
    print("  📁 Check the 'outputs/' folder")
    print("=" * 55)

if __name__ == "__main__":
    visualize()
